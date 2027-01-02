# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-02 04:30 UTC · 229 month-ends 2007-12-31 → 2026-12-31 · 757 tickers with prices · 803 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 9316 | +0.7% | +2.2% | +4.7% | +10.3% | 53% | +22.3% | +1.8% |
| 2 | 9663 | +0.4% | +1.3% | +2.7% | +5.9% | 54% | +17.9% | -2.5% |
| 3 | 9775 | +0.4% | +1.2% | +2.4% | +5.2% | 53% | +17.2% | -3.2% |
| 4 | 9733 | +0.5% | +1.5% | +3.2% | +6.6% | 56% | +18.7% | -1.8% |
| 5 | 9734 | +0.6% | +1.8% | +3.2% | +6.8% | 56% | +18.9% | -1.6% |
| 6 | 9613 | +0.7% | +2.0% | +4.1% | +8.2% | 57% | +20.2% | -0.3% |
| 7 | 9627 | +0.6% | +2.0% | +4.0% | +8.7% | 57% | +20.7% | +0.2% |
| 8 | 9477 | +0.7% | +2.2% | +4.4% | +8.8% | 55% | +20.8% | +0.4% |
| 9 | 9358 | +0.8% | +2.2% | +4.9% | +10.2% | 57% | +22.2% | +1.8% |
| 10 | 9222 | +1.0% | +3.3% | +6.8% | +14.2% | 57% | +26.1% | +5.7% |

Top decile minus bottom decile, 12M excess return: **+3.9 pp**; rank correlation of decile vs 12M excess: **0.55**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 89306 | 15.2% | 3.9% | 5.5% |
| Score decile 10 | 8603 | 23.3% | 7.0% | 7.8% |
| Score decile 1 | 8714 | 17.6% | 5.8% | 6.9% |
| Score top quintile ∩ buy state | 6769 | 21.2% | 5.7% | 6.5% |
| Score top decile ∩ buy state | 3560 | 23.5% | 7.4% | 7.8% |
| Financials lane top decile ∩ buy state | 519 | 11.4% | 0.6% | 5.8% |
| Current gates proxy | 10458 | 17.6% | 5.3% | 9.1% |
| Inflection (buy state + accelerating growth) | 12280 | 17.2% | 4.5% | 5.4% |
| Score top quintile ∩ buy state OR Inflection | 15199 | 17.3% | 4.3% | 5.3% |
| Buy state, any score (all tickers) | 38852 | 14.4% | 3.6% | 5.6% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +16.0% / 61% (n=5162)
- 2020–22: +6.5% / 50% (n=1667)
- 2023–26: +16.1% / 55% (n=1774)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 50270 | +0.9% / +0.3% | 52% | +2.6% / +1.1% | 53% | +10.8% / +3.3% | 54% | +0.2% | +1.0% |
| Caution | 24261 | +0.3% / +0.1% | 51% | +1.0% / +0.3% | 51% | +4.1% / +0.2% | 50% | -0.2% | -2.4% |
| Ignition | 13 | +1.2% / -1.7% | 46% | +9.2% / -3.0% | 46% | +22.0% / +0.1% | 50% | +0.1% | +16.6% |
| Pullback-buy | 321 | -0.7% / -1.4% | 44% | -0.3% / -0.3% | 49% | +4.1% / -1.7% | 48% | -1.0% | -2.0% |
| Breakout | 4927 | +0.5% / +0.1% | 51% | +1.6% / +0.4% | 51% | +7.7% / +1.7% | 53% | -0.0% | +1.7% |
| Confirmed trend | 35855 | +0.6% / +0.2% | 51% | +1.6% / +0.6% | 52% | +7.9% / +2.8% | 54% | +0.1% | +1.9% |
| Base | 35432 | +0.3% / +0.1% | 51% | +0.9% / +0.3% | 51% | +4.2% / +1.2% | 52% | -0.2% | -2.0% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 5182 | +1.2% | +3.4% | +14.0% | 59% |
| Caution | 2870 | +0.6% | +2.2% | +10.5% | 55% |
| Pullback-buy | 71 | +2.3% | +2.1% | +8.8% | 57% |
| Breakout | 876 | +0.7% | +1.4% | +9.9% | 54% |
| Confirmed trend | 6161 | +1.0% | +3.0% | +13.5% | 58% |
| Base | 3462 | +0.6% | +1.8% | +9.0% | 56% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2007-12-31 → 2026-11-30 (228 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +8.7% | +27.4% | 0.46 | -59.3% | 46% | 3 |
| Financials lane: top quintile ∩ Buy state | +9.3% | +23.6% | 0.52 | -60.9% | 52% | 5 |
| Score top decile | +22.4% | +20.5% | 1.10 | -44.5% | 64% | 40 |
| Score top quintile ∩ Buy state | +19.3% | +20.7% | 0.96 | -54.6% | 63% | 32 |
| Score top decile ∩ Buy state | +21.7% | +21.0% | 1.05 | -49.3% | 64% | 17 |
| Score top decile ∩ Confirmed trend | +23.1% | +21.5% | 1.08 | -49.4% | 63% | 15 |
| Buy state only (all tickers) | +14.9% | +15.7% | 0.97 | -45.2% | 63% | 180 |
| Inflection (buy state + accelerating growth) | +17.9% | +17.9% | 1.01 | -45.8% | 63% | 57 |
| Score top quintile ∩ Buy state OR Inflection | +17.5% | +17.7% | 1.00 | -48.9% | 64% | 70 |
| Current gates proxy (beat≥2Q, rev≥20%) | +22.0% | +21.8% | 1.03 | -57.1% | 64% | 51 |
| 12-1 momentum top decile (all) | +21.8% | +21.4% | 1.04 | -55.3% | 68% | 66 |
| Scored universe (equal weight) | +17.4% | +17.3% | 1.02 | -44.6% | 68% | 417 |
| All tickers (equal weight) | +15.7% | +17.5% | 0.93 | -46.0% | 65% | 659 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +24.3% | +18.8% | 1.26 | -26.2% | 58% | 17 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +25.9% | +19.3% | 1.30 | -27.1% | 58% | 15 |
| Score top decile + NDX storm-warning regime | +23.5% | +17.6% | 1.30 | -22.4% | 57% | 40 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +20.2% | +15.9% | 1.24 | -19.5% | 57% | 57 |
| Scored universe (equal weight) + NDX storm-warning regime | +18.4% | +13.9% | 1.29 | -19.1% | 61% | 417 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +24.6% | +18.8% | 1.28 | -25.6% | 59% | 17 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +26.2% | +19.3% | 1.31 | -24.8% | 59% | 15 |
| Score top decile + NDX storm-warning, all-or-nothing | +23.9% | +17.6% | 1.32 | -22.4% | 58% | 40 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +20.3% | +16.0% | 1.24 | -20.0% | 57% | 57 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +18.4% | +14.1% | 1.28 | -22.5% | 61% | 417 |
| S&P 500 | +8.7% | +15.6% | 0.62 | -47.5% | 63% |  |
| S&P 500 + NDX storm-warning regime | +11.0% | +12.7% | 0.89 | -19.1% | 57% |  |
| MSCI ACWI (ETF) | +8.1% | +16.5% | 0.55 | -51.7% | 62% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **1586** across 614 tickers (1148 episodes in names with fundamentals). Median gain 187%, median length 620 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 1586 | 92% | **76%** | 43% | 44% |
| Technical buy state (any) | with fundamentals | 1148 | 93% | **77%** | 44% | 45% |
| Score top quintile | with fundamentals | 1148 | 53% | **44%** | 34% |  |
| Score top quintile ∩ buy state | with fundamentals | 1148 | 46% | **32%** | 18% | 35% |
| Current gates proxy | with fundamentals | 1148 | 40% | **27%** | 18% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 1148 | 77% | **57%** | 29% | 38% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 1148 | 82% | **62%** | 33% | 39% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=1549): median drawdown from peak when the state first turned Caution/Exit **-18%**; median worst drawdown in the 12 months after the peak -38%; episodes with no Caution/Exit within the sample: 2%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2008 | 164 | 25% | 41% | 47% | 60% |
| 2009 | 69 | 17% | 48% | 49% | 57% |
| 2010 | 18 | 50% | 56% | 61% | 61% |
| 2011 | 26 | 35% | 69% | 73% | 81% |
| 2012 | 45 | 31% | 73% | 73% | 91% |
| 2013 | 45 | 49% | 49% | 64% | 91% |
| 2014 | 15 | 47% | 40% | 67% | 93% |
| 2015 | 14 | 57% | 79% | 79% | 93% |
| 2016 | 62 | 44% | 77% | 81% | 92% |
| 2017 | 26 | 50% | 65% | 69% | 88% |
| 2018 | 25 | 60% | 88% | 88% | 96% |
| 2019 | 49 | 55% | 69% | 76% | 88% |
| 2020 | 282 | 20% | 53% | 56% | 77% |
| 2021 | 7 | 14% | 29% | 29% | 29% |
| 2022 | 89 | 51% | 64% | 70% | 76% |
| 2023 | 81 | 41% | 75% | 79% | 91% |
| 2024 | 45 | 44% | 62% | 71% | 82% |
| 2025 | 74 | 16% | 49% | 51% | 78% |
| 2026 | 12 | 0% | 8% | 8% | 8% |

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
| FICO | 2008-11-19 | 2020-12-17 | +4596% | 2016-07-29 | 7% | 2012-01-31 | 30% | yes | -15% |
| CLS.TO | 2022-08-26 | 2026-06-02 | +4284% | 2025-07-31 | 3% | 2024-04-30 | 23% | yes | -30% |
| REGN | 2009-02-27 | 2015-08-05 | +4057% | 2009-08-31 | 62% | 2009-07-31 | 66% | yes | -21% |
| VRT | 2022-06-13 | 2026-05-14 | +3915% | 2023-10-31 | 22% | 2023-04-28 | 62% | yes | -36% |
| GMAB.CO | 2011-09-13 | 2017-09-08 | +3615% | 2014-11-28 | 10% | 2012-08-31 | 47% | yes | -14% |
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
| PLTR | 2022-08-11 | 2025-11-03 | +2099% | 2023-05-31 | 62% | 2023-05-31 | 62% | yes | -29% |
| PWR | 2020-02-04 | 2026-05-06 | +1920% | – |  | 2020-10-30 | 61% | yes | -15% |
| TSLA | 2019-02-13 | 2021-11-04 | +1896% | 2020-10-30 | 11% | 2020-04-30 | 36% | yes | -24% |

## 7. Daily cadence — buy the day the confirmation prints (vs acting at month-ends)

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.


**Universe: core list + fintech add-on** (financials-lane names in the pooled growth top 5% with quality above the bottom quarter join the list; exclusions kept).

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +23.8% | -39.2% | 2026-11-25 | 1.12 | 1474 | 36% | +7.6% | -2.6% | 7% | 0% | 51 / 94 | 20.4 | 34 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +23.3% | -37.5% | 2026-11-25 | 1.13 | 1474 | 36% | +7.6% | -2.6% | 7% | 0% | 51 / 94 | 20.4 | 34 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.1% | -34.2% | 2026-11-23 | 1.12 | 1311 | 38% | +8.0% | -2.3% | 8% | 0% | 67 / 101 | 19.5 | 34 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.7% | -33.1% | 2026-11-20 | 1.22 | 851 | 44% | +13.2% | -2.1% | 12% | 0% | 100 / 144 | 18.1 | 34 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.4% | -30.8% | 2026-11-20 | 1.25 | 851 | 44% | +13.2% | -2.1% | 12% | 0% | 100 / 144 | 18.1 | 34 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.5% | -29.3% | 2025-04-08 | 1.18 | 774 | 43% | +11.3% | -2.7% | 11% | 0% | 99 / 142 | 16.4 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +26.6% | -29.4% | 2026-11-20 | 1.20 | 689 | 49% | +16.3% | -0.8% | 13% | 2% | 127 / 178 | 18.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.3% | -27.9% | 2025-04-07 | 1.23 | 689 | 49% | +16.3% | -0.8% | 13% | 2% | 127 / 178 | 18.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +25.2% | -30.3% | 2009-07-08 | 1.18 | 689 | 49% | +16.3% | -0.6% | 13% | 2% | 127 / 178 | 18.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.1% | -27.9% | 2025-04-08 | 1.19 | 652 | 47% | +13.7% | -1.7% | 12% | 0% | 118 / 167 | 16.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +25.8% | -27.6% | 2025-04-07 | 1.27 | 847 | 49% | +15.8% | -0.8% | 13% | 1% | 130 / 178 | 22.3 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +25.5% | -26.7% | 2025-04-07 | 1.28 | 867 | 49% | +15.7% | -0.6% | 13% | 1% | 130 / 178 | 22.8 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +24.7% | -27.9% | 2011-10-03 | 1.26 | 678 | 52% | +30.4% | +1.3% | 19% | 4% | 193 / 327 | 32.7 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +25.3% | -26.1% | 2011-10-03 | 1.24 | 639 | 50% | +25.7% | -0.3% | 18% | 3% | 165 / 283 | 26.7 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +25.5% | -31.7% | 2026-11-20 | 1.19 | 691 | 50% | +19.3% | -0.3% | 15% | 2% | 140 / 207 | 21.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +25.4% | -29.6% | 2026-11-20 | 1.21 | 697 | 49% | +19.3% | -0.3% | 15% | 2% | 138 / 202 | 20.8 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +26.1% | -29.3% | 2026-11-20 | 1.23 | 705 | 50% | +20.8% | +0.0% | 15% | 2% | 137 / 203 | 21.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.3% | -26.2% | 2018-12-24 | 1.23 | 689 | 49% | +16.3% | -0.8% | 13% | 2% | 127 / 178 | 18.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.1% | -35.3% | 2019-10-08 | 1.12 | 689 | 49% | +16.3% | -0.8% | 13% | 2% | 127 / 178 | 18.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.2% | -38.6% | 2009-07-08 | 1.12 | 689 | 49% | +16.3% | -0.8% | 13% | 2% | 127 / 178 | 18.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +23.2% | -57.9% | 2009-07-08 | 0.99 | 689 | 49% | +16.3% | -0.8% | 13% | 2% | 127 / 178 | 18.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +22.3% | -27.5% | 2026-11-20 | 1.15 | 714 | 49% | +11.0% | -0.2% | 10% | 1% | 94 / 146 | 15.4 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +24.9% | -26.1% | 2026-11-20 | 1.21 | 703 | 48% | +14.0% | -0.8% | 13% | 2% | 113 / 168 | 17.4 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +25.2% | -27.5% | 2026-11-20 | 1.18 | 592 | 45% | +14.6% | -2.3% | 12% | 1% | 111 / 167 | 14.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +24.8% | -26.2% | 2026-11-20 | 1.20 | 664 | 48% | +15.2% | -0.9% | 13% | 1% | 126 / 177 | 17.3 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +26.9% | -26.7% | 2025-04-07 | 1.28 | 626 | 49% | +17.1% | -0.7% | 14% | 1% | 128 / 180 | 16.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +25.9% | -26.8% | 2018-12-24 | 1.24 | 571 | 48% | +17.0% | -1.2% | 14% | 1% | 127 / 179 | 15.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +26.3% | -26.5% | 2026-11-25 | 1.25 | 537 | 48% | +17.3% | -1.5% | 14% | 1% | 125 / 178 | 14.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +29.6% | -28.6% | 2025-04-07 | 1.36 | 938 | 49% | +17.9% | -0.6% | 13% | 1% | 117 / 164 | 22.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +28.7% | -30.3% | 2009-07-08 | 1.31 | 938 | 49% | +17.5% | -0.3% | 14% | 1% | 117 / 164 | 22.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +20.2% | -29.5% | 2011-10-03 | 1.11 | 689 | 49% | +16.3% | -0.8% | 13% | 2% | 127 / 178 | 18.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +22.5% | -29.2% | 2011-10-03 | 1.18 | 689 | 49% | +16.3% | -0.8% | 13% | 2% | 127 / 178 | 18.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +19.9% | -29.5% | 2011-10-03 | 1.07 | 689 | 49% | +16.3% | -0.8% | 13% | 2% | 127 / 178 | 18.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +20.8% | -29.0% | 2011-12-19 | 1.11 | 689 | 49% | +16.3% | -0.8% | 13% | 2% | 127 / 178 | 18.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +34.0% | -34.8% | 2009-07-08 | 1.32 | 689 | 49% | +16.3% | -0.8% | 13% | 2% | 127 / 178 | 18.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +29.3% | -27.9% | 2025-04-07 | 1.27 | 689 | 49% | +16.3% | -0.8% | 13% | 2% | 127 / 178 | 18.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +28.4% | -27.9% | 2025-04-07 | 1.26 | 689 | 49% | +16.3% | -0.8% | 13% | 2% | 127 / 178 | 18.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +25.3% | -27.9% | 2025-04-07 | 1.21 | 778 | 47% | +15.5% | -1.5% | 13% | 1% | 118 / 168 | 18.9 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +26.2% | -28.4% | 2020-04-03 | 1.23 | 778 | 47% | +15.5% | -1.5% | 13% | 1% | 118 / 168 | 18.9 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +28.4% | -31.6% | 2020-04-01 | 1.26 | 778 | 47% | +15.5% | -1.5% | 13% | 1% | 118 / 168 | 18.9 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +27.1% | -29.5% | 2020-04-03 | 1.24 | 778 | 47% | +15.5% | -1.5% | 13% | 1% | 118 / 168 | 18.9 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +29.3% | -32.7% | 2020-04-03 | 1.27 | 778 | 47% | +15.5% | -1.5% | 13% | 1% | 118 / 168 | 18.9 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +28.9% | -32.8% | 2020-04-03 | 1.26 | 778 | 47% | +15.5% | -1.5% | 13% | 1% | 118 / 168 | 18.9 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +26.2% | -29.2% | 2020-04-03 | 1.22 | 790 | 48% | +15.4% | -1.4% | 13% | 1% | 108 / 160 | 18.5 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +28.5% | -32.6% | 2020-04-01 | 1.27 | 790 | 48% | +15.4% | -1.4% | 13% | 1% | 108 / 160 | 18.5 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +28.8% | -33.7% | 2020-04-03 | 1.26 | 790 | 48% | +15.4% | -1.4% | 13% | 1% | 108 / 160 | 18.5 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +29.0% | -33.9% | 2020-04-03 | 1.27 | 790 | 48% | +15.4% | -1.4% | 13% | 1% | 108 / 160 | 18.5 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +28.3% | -27.9% | 2025-04-07 | 1.27 | 715 | 47% | +16.0% | -1.5% | 13% | 2% | 127 / 177 | 18.4 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +33.5% | -27.9% | 2025-04-07 | 1.37 | 715 | 47% | +16.0% | -1.5% | 13% | 2% | 127 / 177 | 18.4 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +31.4% | -27.9% | 2025-04-07 | 1.34 | 689 | 49% | +16.3% | -0.8% | 13% | 2% | 127 / 178 | 18.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +28.9% | -34.8% | 2009-07-08 | 1.21 | 689 | 49% | +16.3% | -0.8% | 13% | 2% | 127 / 178 | 18.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +32.0% | -34.8% | 2009-07-08 | 1.27 | 689 | 49% | +16.3% | -0.8% | 13% | 2% | 127 / 178 | 18.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +24.8% | -34.8% | 2009-07-08 | 1.15 | 689 | 49% | +16.3% | -0.8% | 13% | 2% | 127 / 178 | 18.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +28.1% | -34.8% | 2009-07-08 | 1.17 | 689 | 49% | +16.3% | -0.8% | 13% | 2% | 127 / 178 | 18.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +30.4% | -34.8% | 2009-07-08 | 1.23 | 689 | 49% | +16.3% | -0.8% | 13% | 2% | 127 / 178 | 18.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +29.1% | -35.5% | 2009-07-08 | 1.23 | 689 | 49% | +16.3% | -0.8% | 13% | 2% | 127 / 178 | 18.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +34.3% | -35.5% | 2009-07-08 | 1.34 | 689 | 49% | +16.3% | -0.8% | 13% | 2% | 127 / 178 | 18.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +37.5% | -35.5% | 2009-07-08 | 1.39 | 689 | 49% | +16.3% | -0.8% | 13% | 2% | 127 / 178 | 18.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +30.0% | -35.5% | 2009-07-08 | 1.27 | 689 | 49% | +16.3% | -0.8% | 13% | 2% | 127 / 178 | 18.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +33.5% | -35.5% | 2009-07-08 | 1.30 | 689 | 49% | +16.3% | -0.8% | 13% | 2% | 127 / 178 | 18.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +35.8% | -35.5% | 2009-07-08 | 1.35 | 689 | 49% | +16.3% | -0.8% | 13% | 2% | 127 / 178 | 18.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +30.5% | -27.9% | 2025-04-07 | 1.29 | 689 | 49% | +16.3% | -0.8% | 13% | 2% | 127 / 178 | 18.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +33.8% | -27.9% | 2025-04-07 | 1.35 | 689 | 49% | +16.3% | -0.8% | 13% | 2% | 127 / 178 | 18.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +35.3% | -27.9% | 2025-04-07 | 1.38 | 689 | 49% | +16.3% | -0.8% | 13% | 2% | 127 / 178 | 18.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +36.4% | -27.9% | 2025-04-07 | 1.40 | 689 | 49% | +16.3% | -0.8% | 13% | 2% | 127 / 178 | 18.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm, 2x in V windows | +34.7% | -28.6% | 2025-04-07 | 1.46 | 938 | 49% | +17.9% | -0.6% | 13% | 1% | 117 / 164 | 22.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +39.1% | -35.5% | 2009-07-08 | 1.46 | 938 | 49% | +17.9% | -0.6% | 13% | 1% | 117 / 164 | 22.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed [executed one close later] | +37.2% | -41.4% | 2009-07-08 | 1.39 | 938 | 49% | +17.5% | -0.3% | 14% | 1% | 117 / 164 | 22.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm, 2x in V windows | +34.4% | -29.8% | 2025-04-07 | 1.44 | 914 | 50% | +19.9% | -0.2% | 14% | 1% | 128 / 175 | 23.5 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +38.6% | -35.5% | 2009-07-08 | 1.43 | 914 | 50% | +19.9% | -0.2% | 14% | 1% | 128 / 175 | 23.5 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm, 2x in V windows | +34.6% | -29.0% | 2025-04-07 | 1.43 | 884 | 50% | +20.0% | -0.2% | 15% | 1% | 137 / 183 | 23.8 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +38.7% | -35.5% | 2009-07-08 | 1.43 | 884 | 50% | +20.0% | -0.2% | 15% | 1% | 137 / 183 | 23.8 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm, 2x in V windows | +33.2% | -30.5% | 2026-11-20 | 1.39 | 921 | 49% | +19.5% | -0.8% | 15% | 1% | 132 / 180 | 24.4 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +37.3% | -35.5% | 2009-07-08 | 1.39 | 921 | 49% | +19.5% | -0.8% | 15% | 1% | 132 / 180 | 24.4 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +34.7% | -28.6% | 2025-04-07 | 1.42 | 938 | 49% | +17.9% | -0.6% | 13% | 1% | 117 / 164 | 22.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book [executed one close later] | +33.4% | -30.3% | 2009-07-08 | 1.36 | 938 | 49% | +17.5% | -0.3% | 14% | 1% | 117 / 164 | 22.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +37.9% | -28.6% | 2025-04-07 | 1.47 | 938 | 49% | +17.9% | -0.6% | 13% | 1% | 117 / 164 | 22.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book [executed one close later] | +35.9% | -30.3% | 2009-07-08 | 1.40 | 938 | 49% | +17.5% | -0.3% | 14% | 1% | 117 / 164 | 22.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +39.1% | -28.6% | 2025-04-07 | 1.49 | 938 | 49% | +17.9% | -0.6% | 13% | 1% | 117 / 164 | 22.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book [executed one close later] | +37.2% | -30.3% | 2009-07-08 | 1.42 | 938 | 49% | +17.5% | -0.3% | 14% | 1% | 117 / 164 | 22.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.7% | -28.6% | 2025-04-07 | 1.51 | 938 | 49% | +17.9% | -0.6% | 13% | 1% | 117 / 164 | 22.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +37.8% | -30.3% | 2009-07-08 | 1.44 | 938 | 49% | +17.5% | -0.3% | 14% | 1% | 117 / 164 | 22.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +26.4% | -32.1% | 2026-11-20 | 1.21 | 813 | 47% | +16.0% | -1.3% | 13% | 2% | 129 / 179 | 21.4 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +25.7% | -28.6% | 2026-11-20 | 1.23 | 813 | 47% | +16.0% | -1.3% | 13% | 2% | 129 / 179 | 21.4 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +24.9% | -30.3% | 2026-11-23 | 1.21 | 826 | 46% | +13.9% | -1.7% | 12% | 1% | 118 / 165 | 20.1 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +22.7% | -53.8% | 2009-07-08 | 0.99 | 813 | 47% | +16.0% | -1.3% | 13% | 2% | 129 / 179 | 21.4 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +34.3% | -36.4% | 2009-07-08 | 1.33 | 813 | 47% | +16.0% | -1.3% | 13% | 2% | 129 / 179 | 21.4 | 34 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.0% | -38.7% | 2026-11-23 | 1.14 | 669 | 46% | +13.9% | -2.1% | 12% | 1% | 120 / 163 | 16.0 | 34 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.5% | -36.5% | 2026-11-23 | 1.15 | 669 | 46% | +13.9% | -2.1% | 12% | 1% | 120 / 163 | 16.0 | 34 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.5% | -35.4% | 2026-11-23 | 1.14 | 633 | 47% | +13.3% | -1.5% | 12% | 1% | 118 / 160 | 15.0 | 34 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +28.0% | -31.2% | 2026-11-20 | 1.25 | 721 | 48% | +19.0% | -1.4% | 14% | 2% | 152 / 199 | 21.2 | 34 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +26.9% | -28.7% | 2026-11-20 | 1.25 | 721 | 48% | +19.0% | -1.4% | 14% | 2% | 152 / 199 | 21.2 | 34 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.9% | -28.8% | 2025-04-07 | 1.27 | 737 | 47% | +16.9% | -1.1% | 14% | 1% | 123 / 182 | 20.0 | 34 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.7% | -26.6% | 2018-12-24 | 1.24 | 721 | 48% | +19.0% | -1.4% | 14% | 2% | 152 / 199 | 21.2 | 34 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.3% | -34.6% | 2019-10-02 | 1.13 | 721 | 48% | +19.0% | -1.4% | 14% | 2% | 152 / 199 | 21.2 | 34 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +22.5% | -32.5% | 2009-07-08 | 1.13 | 721 | 48% | +19.0% | -1.4% | 14% | 2% | 152 / 199 | 21.2 | 34 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +23.8% | -54.2% | 2008-10-27 | 1.01 | 721 | 48% | +19.0% | -1.4% | 14% | 2% | 152 / 199 | 21.2 | 34 |
| G15.U100.G67 | daily | Caution/Exit | drift | storm | +23.8% | -31.3% | 2025-04-10 | 1.11 | 1462 | 36% | +7.1% | -2.8% | 7% | 0% | 49 / 94 | 20.0 | 35 |
| G15.U100.G67 | daily | Caution/Exit | monthly EW | storm | +23.4% | -29.5% | 2025-04-10 | 1.12 | 1462 | 36% | +7.1% | -2.8% | 7% | 0% | 49 / 94 | 20.0 | 35 |
| G15.U100.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +22.9% | -29.5% | 2025-04-11 | 1.10 | 1305 | 37% | +7.4% | -2.5% | 7% | 0% | 63 / 100 | 19.2 | 35 |
| G15.U100.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.1% | -27.2% | 2025-04-11 | 1.16 | 859 | 43% | +11.2% | -2.7% | 11% | 0% | 99 / 142 | 18.0 | 35 |
| G15.U100.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.1% | -26.1% | 2025-04-07 | 1.19 | 859 | 43% | +11.2% | -2.7% | 11% | 0% | 99 / 142 | 18.0 | 35 |
| G15.U100.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.3% | -27.4% | 2011-08-22 | 1.13 | 779 | 42% | +10.1% | -3.3% | 11% | 0% | 99 / 140 | 16.3 | 35 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +25.4% | -28.3% | 2025-04-07 | 1.15 | 689 | 49% | +14.9% | -0.8% | 13% | 1% | 131 / 178 | 18.1 | 35 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +25.3% | -27.3% | 2025-04-07 | 1.18 | 689 | 49% | +14.9% | -0.8% | 13% | 1% | 131 / 178 | 18.1 | 35 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +24.4% | -30.3% | 2009-07-08 | 1.14 | 689 | 49% | +15.0% | -0.2% | 13% | 2% | 131 / 178 | 18.1 | 35 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.7% | -26.2% | 2018-12-24 | 1.13 | 654 | 46% | +12.3% | -1.9% | 12% | 0% | 119 / 166 | 16.1 | 35 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.1% | -26.4% | 2018-12-24 | 1.16 | 689 | 49% | +14.9% | -0.8% | 13% | 1% | 131 / 178 | 18.1 | 35 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +18.7% | -30.4% | 2019-03-06 | 1.05 | 689 | 49% | +14.9% | -0.8% | 13% | 1% | 131 / 178 | 18.1 | 35 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.0% | -37.2% | 2009-07-08 | 1.07 | 689 | 49% | +14.9% | -0.8% | 13% | 1% | 131 / 178 | 18.1 | 35 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +22.7% | -55.9% | 2009-07-08 | 0.97 | 689 | 49% | +14.9% | -0.8% | 13% | 1% | 131 / 178 | 18.1 | 35 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +28.7% | -27.4% | 2025-04-07 | 1.32 | 933 | 50% | +16.7% | -0.4% | 13% | 1% | 118 / 163 | 22.4 | 35 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +27.8% | -30.3% | 2009-07-08 | 1.27 | 933 | 50% | +16.4% | -0.3% | 13% | 1% | 118 / 163 | 22.4 | 35 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +38.3% | -27.8% | 2010-07-02 | 1.44 | 933 | 50% | +16.7% | -0.4% | 13% | 1% | 118 / 163 | 22.4 | 35 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +36.2% | -30.3% | 2009-07-08 | 1.37 | 933 | 50% | +16.4% | -0.3% | 13% | 1% | 118 / 163 | 22.4 | 35 |
| G15.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +25.5% | -28.1% | 2025-04-07 | 1.16 | 802 | 47% | +15.0% | -1.6% | 13% | 1% | 130 / 180 | 21.2 | 35 |
| G15.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +25.0% | -27.2% | 2025-04-07 | 1.19 | 802 | 47% | +15.0% | -1.6% | 13% | 1% | 130 / 180 | 21.2 | 35 |
| G15.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +23.9% | -26.9% | 2025-04-08 | 1.16 | 819 | 46% | +12.8% | -2.4% | 12% | 0% | 117 / 165 | 19.9 | 35 |
| G15.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.3% | -29.4% | 2025-04-11 | 1.11 | 663 | 46% | +12.0% | -2.1% | 11% | 1% | 118 / 157 | 15.3 | 35 |
| G15.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.9% | -27.3% | 2025-04-11 | 1.12 | 663 | 46% | +12.0% | -2.1% | 11% | 1% | 118 / 157 | 15.3 | 35 |
| G15.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.0% | -29.4% | 2019-01-14 | 1.11 | 619 | 47% | +11.7% | -1.6% | 12% | 1% | 117 / 155 | 14.2 | 35 |
| G15.U100.G67 | month-end | Caution/Exit | drift | storm | +25.9% | -27.6% | 2025-04-07 | 1.16 | 720 | 47% | +16.9% | -1.5% | 14% | 1% | 151 / 193 | 20.6 | 35 |
| G15.U100.G67 | month-end | Caution/Exit | monthly EW | storm | +24.9% | -26.1% | 2025-04-07 | 1.15 | 720 | 47% | +16.9% | -1.5% | 14% | 1% | 151 / 193 | 20.6 | 35 |
| G15.U100.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +25.9% | -27.9% | 2018-11-20 | 1.18 | 737 | 46% | +14.5% | -1.4% | 13% | 1% | 122 / 176 | 19.4 | 35 |
| G15.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +21.8% | -27.8% | 2018-12-24 | 1.14 | 720 | 47% | +16.9% | -1.5% | 14% | 1% | 151 / 193 | 20.6 | 35 |
| G15.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.5% | -32.4% | 2019-03-06 | 1.03 | 720 | 47% | +16.9% | -1.5% | 14% | 1% | 151 / 193 | 20.6 | 35 |
| G15.U100.G67 | month-end | Caution/Exit | monthly EW | trend half | +21.0% | -31.5% | 2009-07-08 | 1.06 | 720 | 47% | +16.9% | -1.5% | 14% | 1% | 151 / 193 | 20.6 | 35 |
| G15.U100.G67 | month-end | Caution/Exit | monthly EW | none | +22.9% | -52.9% | 2008-10-27 | 0.96 | 720 | 47% | +16.9% | -1.5% | 14% | 1% | 151 / 193 | 20.6 | 35 |
| G14.Q75.G67 | daily | Caution/Exit | drift | storm | +23.5% | -41.7% | 2026-11-25 | 1.10 | 1381 | 36% | +7.4% | -2.7% | 8% | 0% | 53 / 94 | 19.0 | 32 |
| G14.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +23.0% | -39.9% | 2026-11-25 | 1.10 | 1381 | 36% | +7.4% | -2.7% | 8% | 0% | 53 / 94 | 19.0 | 32 |
| G14.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +22.7% | -37.4% | 2026-11-25 | 1.09 | 1226 | 38% | +7.7% | -2.4% | 8% | 0% | 70 / 101 | 18.2 | 32 |
| G14.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.8% | -32.8% | 2026-11-20 | 1.18 | 812 | 44% | +12.7% | -2.2% | 11% | 0% | 100 / 143 | 17.1 | 32 |
| G14.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.2% | -30.4% | 2026-11-20 | 1.20 | 812 | 44% | +12.7% | -2.2% | 11% | 0% | 100 / 143 | 17.1 | 32 |
| G14.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.9% | -29.7% | 2026-03-30 | 1.11 | 734 | 43% | +10.9% | -2.9% | 11% | 0% | 99 / 141 | 15.4 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +25.9% | -31.2% | 2026-11-20 | 1.17 | 656 | 48% | +16.1% | -0.9% | 13% | 2% | 128 / 176 | 17.1 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +25.4% | -28.6% | 2026-11-20 | 1.20 | 656 | 48% | +16.1% | -0.9% | 13% | 2% | 128 / 176 | 17.1 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +24.4% | -30.3% | 2009-07-08 | 1.15 | 656 | 48% | +16.1% | -1.0% | 13% | 2% | 128 / 176 | 17.1 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.8% | -30.8% | 2026-03-30 | 1.14 | 616 | 46% | +13.6% | -2.0% | 12% | 1% | 118 / 165 | 15.1 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.5% | -26.2% | 2026-11-20 | 1.19 | 656 | 48% | +16.1% | -0.9% | 13% | 2% | 128 / 176 | 17.1 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.3% | -34.7% | 2019-10-08 | 1.08 | 656 | 48% | +16.1% | -0.9% | 13% | 2% | 128 / 176 | 17.1 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.4% | -38.6% | 2009-07-08 | 1.08 | 656 | 48% | +16.1% | -0.9% | 13% | 2% | 128 / 176 | 17.1 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +22.2% | -57.9% | 2009-07-08 | 0.95 | 656 | 48% | +16.1% | -0.9% | 13% | 2% | 128 / 176 | 17.1 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +29.6% | -27.8% | 2025-04-07 | 1.36 | 904 | 49% | +18.0% | -0.6% | 13% | 1% | 117 / 163 | 21.7 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +28.7% | -30.3% | 2009-07-08 | 1.31 | 904 | 49% | +17.7% | -0.3% | 13% | 1% | 117 / 163 | 21.7 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.6% | -27.8% | 2025-04-07 | 1.50 | 904 | 49% | +18.0% | -0.6% | 13% | 1% | 117 / 163 | 21.7 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +37.8% | -30.3% | 2009-07-08 | 1.43 | 904 | 49% | +17.7% | -0.3% | 13% | 1% | 117 / 163 | 21.7 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +26.3% | -32.8% | 2026-11-20 | 1.19 | 771 | 47% | +15.9% | -1.2% | 13% | 2% | 130 / 178 | 20.3 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +25.4% | -29.5% | 2026-11-20 | 1.21 | 771 | 47% | +15.9% | -1.2% | 13% | 2% | 130 / 178 | 20.3 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +24.8% | -30.2% | 2026-11-23 | 1.19 | 778 | 47% | +13.8% | -1.3% | 11% | 1% | 119 / 165 | 18.9 | 32 |
| G14.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.6% | -39.4% | 2026-11-23 | 1.11 | 636 | 46% | +13.1% | -2.2% | 11% | 1% | 118 / 160 | 15.0 | 32 |
| G14.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.2% | -37.5% | 2026-11-23 | 1.12 | 636 | 46% | +13.1% | -2.2% | 11% | 1% | 118 / 160 | 15.0 | 32 |
| G14.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -35.4% | 2026-11-23 | 1.13 | 599 | 47% | +12.7% | -1.5% | 12% | 1% | 115 / 157 | 14.0 | 32 |
| G14.Q75.G67 | month-end | Caution/Exit | drift | storm | +27.9% | -31.9% | 2026-11-20 | 1.24 | 685 | 49% | +18.7% | -0.7% | 14% | 2% | 151 / 197 | 20.0 | 32 |
| G14.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +26.7% | -29.7% | 2026-11-20 | 1.23 | 685 | 49% | +18.7% | -0.7% | 14% | 2% | 151 / 197 | 20.0 | 32 |
| G14.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.3% | -28.7% | 2025-04-07 | 1.24 | 694 | 48% | +16.2% | -0.8% | 13% | 1% | 123 / 180 | 18.6 | 32 |
| G14.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.5% | -27.3% | 2026-11-20 | 1.22 | 685 | 49% | +18.7% | -0.7% | 14% | 2% | 151 / 197 | 20.0 | 32 |
| G14.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.0% | -34.1% | 2019-10-02 | 1.11 | 685 | 49% | +18.7% | -0.7% | 14% | 2% | 151 / 197 | 20.0 | 32 |
| G14.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +22.2% | -32.6% | 2009-07-08 | 1.11 | 685 | 49% | +18.7% | -0.7% | 14% | 2% | 151 / 197 | 20.0 | 32 |
| G14.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +23.4% | -54.4% | 2008-10-27 | 0.99 | 685 | 49% | +18.7% | -0.7% | 14% | 2% | 151 / 197 | 20.0 | 32 |
| G14.U100.G67 | daily | Caution/Exit | drift | storm | +22.3% | -32.3% | 2025-04-10 | 1.04 | 1392 | 35% | +6.5% | -3.0% | 7% | 0% | 48 / 91 | 18.5 | 33 |
| G14.U100.G67 | daily | Caution/Exit | monthly EW | storm | +21.7% | -30.6% | 2025-04-10 | 1.04 | 1392 | 35% | +6.5% | -3.0% | 7% | 0% | 48 / 91 | 18.5 | 33 |
| G14.U100.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +21.1% | -30.8% | 2025-04-11 | 1.02 | 1239 | 37% | +6.7% | -2.6% | 7% | 0% | 62 / 97 | 17.7 | 33 |
| G14.U100.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.3% | -28.0% | 2025-04-07 | 1.16 | 810 | 43% | +10.9% | -2.5% | 11% | 0% | 99 / 140 | 16.7 | 33 |
| G14.U100.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.3% | -26.9% | 2025-04-07 | 1.18 | 810 | 43% | +10.9% | -2.5% | 11% | 0% | 99 / 140 | 16.7 | 33 |
| G14.U100.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.6% | -28.2% | 2025-04-07 | 1.09 | 730 | 42% | +9.6% | -3.1% | 11% | 0% | 98 / 137 | 15.0 | 33 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +26.1% | -28.8% | 2025-04-07 | 1.16 | 648 | 49% | +14.9% | -0.5% | 13% | 1% | 132 / 175 | 16.7 | 33 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +25.8% | -27.7% | 2025-04-07 | 1.19 | 648 | 49% | +14.9% | -0.5% | 13% | 1% | 132 / 175 | 16.7 | 33 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +24.8% | -30.3% | 2009-07-08 | 1.14 | 648 | 50% | +15.0% | -0.2% | 13% | 2% | 132 / 175 | 16.7 | 33 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.8% | -27.3% | 2025-04-08 | 1.12 | 610 | 46% | +12.1% | -1.9% | 12% | 0% | 119 / 162 | 14.7 | 33 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.5% | -25.9% | 2018-12-24 | 1.17 | 648 | 49% | +14.9% | -0.5% | 13% | 1% | 132 / 175 | 16.7 | 33 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.0% | -30.7% | 2019-03-06 | 1.05 | 648 | 49% | +14.9% | -0.5% | 13% | 1% | 132 / 175 | 16.7 | 33 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.5% | -37.2% | 2009-07-08 | 1.07 | 648 | 49% | +14.9% | -0.5% | 13% | 1% | 132 / 175 | 16.7 | 33 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +23.4% | -55.9% | 2009-07-08 | 0.98 | 648 | 49% | +14.9% | -0.5% | 13% | 1% | 132 / 175 | 16.7 | 33 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +29.6% | -27.8% | 2025-04-07 | 1.33 | 888 | 50% | +17.1% | -0.1% | 13% | 1% | 119 / 161 | 21.1 | 33 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +28.7% | -30.3% | 2009-07-08 | 1.29 | 888 | 50% | +16.8% | -0.2% | 13% | 1% | 119 / 161 | 21.1 | 33 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.2% | -27.8% | 2010-07-02 | 1.45 | 888 | 50% | +17.1% | -0.1% | 13% | 1% | 119 / 161 | 21.1 | 33 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +37.1% | -30.3% | 2009-07-08 | 1.38 | 888 | 50% | +16.8% | -0.2% | 13% | 1% | 119 / 161 | 21.1 | 33 |
| G14.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +25.0% | -28.2% | 2025-04-07 | 1.13 | 760 | 47% | +13.9% | -1.4% | 12% | 1% | 132 / 175 | 19.6 | 33 |
| G14.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +24.4% | -26.7% | 2025-04-07 | 1.15 | 760 | 47% | +13.9% | -1.4% | 12% | 1% | 132 / 175 | 19.6 | 33 |
| G14.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +23.1% | -27.3% | 2025-04-08 | 1.11 | 775 | 45% | +11.9% | -2.4% | 11% | 0% | 116 / 160 | 18.2 | 33 |
| G14.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.1% | -30.2% | 2025-04-11 | 1.09 | 621 | 47% | +11.4% | -1.5% | 11% | 1% | 118 / 156 | 14.2 | 33 |
| G14.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.6% | -28.4% | 2011-11-25 | 1.10 | 621 | 47% | +11.4% | -1.5% | 11% | 1% | 118 / 156 | 14.2 | 33 |
| G14.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.9% | -31.7% | 2011-11-25 | 1.06 | 578 | 47% | +11.1% | -1.4% | 11% | 1% | 118 / 153 | 13.1 | 33 |
| G14.U100.G67 | month-end | Caution/Exit | drift | storm | +25.6% | -29.1% | 2025-04-07 | 1.14 | 681 | 47% | +16.1% | -1.1% | 14% | 1% | 151 / 191 | 19.3 | 33 |
| G14.U100.G67 | month-end | Caution/Exit | monthly EW | storm | +24.7% | -27.1% | 2025-04-07 | 1.14 | 681 | 47% | +16.1% | -1.1% | 14% | 1% | 151 / 191 | 19.3 | 33 |
| G14.U100.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +25.4% | -28.1% | 2025-04-07 | 1.15 | 692 | 47% | +14.2% | -1.1% | 13% | 1% | 122 / 174 | 18.0 | 33 |
| G14.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +21.8% | -27.8% | 2018-12-24 | 1.13 | 681 | 47% | +16.1% | -1.1% | 14% | 1% | 151 / 191 | 19.3 | 33 |
| G14.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.6% | -32.4% | 2019-03-06 | 1.02 | 681 | 47% | +16.1% | -1.1% | 14% | 1% | 151 / 191 | 19.3 | 33 |
| G14.U100.G67 | month-end | Caution/Exit | monthly EW | trend half | +21.0% | -31.2% | 2009-07-08 | 1.05 | 681 | 47% | +16.1% | -1.1% | 14% | 1% | 151 / 191 | 19.3 | 33 |
| G14.U100.G67 | month-end | Caution/Exit | monthly EW | none | +22.8% | -52.4% | 2008-10-27 | 0.95 | 681 | 47% | +16.1% | -1.1% | 14% | 1% | 151 / 191 | 19.3 | 33 |
| G13.Q75.G67 | daily | Caution/Exit | drift | storm | +24.1% | -43.6% | 2026-11-20 | 1.11 | 1323 | 36% | +7.5% | -2.7% | 7% | 0% | 53 / 93 | 18.1 | 30 |
| G13.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +23.6% | -41.7% | 2026-11-20 | 1.12 | 1323 | 36% | +7.5% | -2.7% | 7% | 0% | 53 / 93 | 18.1 | 30 |
| G13.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.7% | -40.2% | 2026-11-20 | 1.11 | 1168 | 38% | +8.0% | -2.4% | 8% | 0% | 69 / 100 | 17.3 | 30 |
| G13.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.9% | -34.9% | 2026-11-20 | 1.17 | 777 | 43% | +12.6% | -2.7% | 11% | 1% | 98 / 140 | 16.0 | 30 |
| G13.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.3% | -32.7% | 2026-11-20 | 1.19 | 777 | 43% | +12.6% | -2.7% | 11% | 1% | 98 / 140 | 16.0 | 30 |
| G13.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.3% | -30.4% | 2026-03-30 | 1.12 | 696 | 42% | +10.9% | -3.1% | 11% | 0% | 98 / 138 | 14.4 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +26.0% | -32.4% | 2026-11-20 | 1.16 | 631 | 47% | +15.9% | -1.6% | 13% | 2% | 125 / 173 | 16.1 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +25.4% | -29.5% | 2026-11-20 | 1.18 | 631 | 47% | +15.9% | -1.6% | 13% | 2% | 125 / 173 | 16.1 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +24.5% | -29.5% | 2026-11-20 | 1.13 | 631 | 47% | +15.9% | -1.3% | 13% | 2% | 125 / 173 | 16.1 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.4% | -33.7% | 2026-11-20 | 1.11 | 588 | 45% | +13.5% | -2.6% | 12% | 1% | 113 / 163 | 14.2 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.4% | -27.0% | 2018-12-24 | 1.16 | 631 | 47% | +15.9% | -1.6% | 13% | 2% | 125 / 173 | 16.1 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.2% | -34.6% | 2019-10-08 | 1.05 | 631 | 47% | +15.9% | -1.6% | 13% | 2% | 125 / 173 | 16.1 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.0% | -34.6% | 2009-07-08 | 1.05 | 631 | 47% | +15.9% | -1.6% | 13% | 2% | 125 / 173 | 16.1 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +22.2% | -54.2% | 2009-07-08 | 0.94 | 631 | 47% | +15.9% | -1.6% | 13% | 2% | 125 / 173 | 16.1 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +29.3% | -28.2% | 2025-04-07 | 1.34 | 879 | 49% | +17.7% | -0.8% | 13% | 1% | 113 / 160 | 20.7 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +28.5% | -29.6% | 2025-04-07 | 1.29 | 879 | 49% | +17.3% | -0.7% | 13% | 1% | 113 / 160 | 20.7 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.0% | -28.2% | 2025-04-07 | 1.47 | 879 | 49% | +17.7% | -0.8% | 13% | 1% | 113 / 160 | 20.7 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +37.3% | -29.6% | 2025-04-07 | 1.41 | 879 | 49% | +17.3% | -0.7% | 13% | 1% | 113 / 160 | 20.7 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.0% | -34.0% | 2026-11-20 | 1.21 | 741 | 47% | +15.8% | -1.4% | 13% | 2% | 132 / 178 | 19.4 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.3% | -30.4% | 2026-11-20 | 1.23 | 741 | 47% | +15.8% | -1.4% | 13% | 2% | 132 / 178 | 19.4 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.5% | -32.7% | 2026-11-20 | 1.21 | 746 | 47% | +13.9% | -1.7% | 11% | 1% | 118 / 165 | 18.1 | 30 |
| G13.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.3% | -40.7% | 2026-11-20 | 1.09 | 597 | 45% | +13.1% | -2.4% | 12% | 1% | 116 / 159 | 14.0 | 30 |
| G13.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.9% | -38.6% | 2026-11-20 | 1.09 | 597 | 45% | +13.1% | -2.4% | 12% | 1% | 116 / 159 | 14.0 | 30 |
| G13.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.5% | -38.5% | 2026-11-20 | 1.08 | 561 | 47% | +12.8% | -1.8% | 12% | 1% | 115 / 157 | 13.0 | 30 |
| G13.Q75.G67 | month-end | Caution/Exit | drift | storm | +28.1% | -32.8% | 2026-11-20 | 1.23 | 656 | 48% | +17.8% | -0.8% | 14% | 2% | 152 / 195 | 19.0 | 30 |
| G13.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +26.9% | -30.5% | 2026-11-20 | 1.23 | 656 | 48% | +17.8% | -0.8% | 14% | 2% | 152 / 195 | 19.0 | 30 |
| G13.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.7% | -29.7% | 2026-11-20 | 1.24 | 664 | 48% | +16.2% | -1.0% | 14% | 1% | 123 / 179 | 17.8 | 30 |
| G13.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.8% | -27.9% | 2026-11-20 | 1.22 | 656 | 48% | +17.8% | -0.8% | 14% | 2% | 152 / 195 | 19.0 | 30 |
| G13.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.4% | -33.5% | 2019-10-02 | 1.11 | 656 | 48% | +17.8% | -0.8% | 14% | 2% | 152 / 195 | 19.0 | 30 |
| G13.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +22.8% | -32.5% | 2009-07-08 | 1.12 | 656 | 48% | +17.8% | -0.8% | 14% | 2% | 152 / 195 | 19.0 | 30 |
| G13.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +24.2% | -54.1% | 2008-10-27 | 1.01 | 656 | 48% | +17.8% | -0.8% | 14% | 2% | 152 / 195 | 19.0 | 30 |
| G13.U100.G67 | daily | Caution/Exit | drift | storm | +22.2% | -32.9% | 2026-11-25 | 1.03 | 1310 | 34% | +6.5% | -3.1% | 7% | 0% | 48 / 91 | 17.4 | 31 |
| G13.U100.G67 | daily | Caution/Exit | monthly EW | storm | +21.7% | -30.9% | 2026-11-25 | 1.03 | 1310 | 34% | +6.5% | -3.1% | 7% | 0% | 48 / 91 | 17.4 | 31 |
| G13.U100.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +21.1% | -30.1% | 2025-04-11 | 1.01 | 1163 | 36% | +6.8% | -2.8% | 7% | 0% | 62 / 97 | 16.6 | 31 |
| G13.U100.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.4% | -29.2% | 2025-04-07 | 1.15 | 762 | 43% | +11.1% | -2.6% | 11% | 1% | 98 / 140 | 15.7 | 31 |
| G13.U100.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.3% | -27.8% | 2025-04-07 | 1.17 | 762 | 43% | +11.1% | -2.6% | 11% | 1% | 98 / 140 | 15.7 | 31 |
| G13.U100.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.4% | -30.3% | 2026-03-30 | 1.07 | 680 | 42% | +10.0% | -3.1% | 11% | 0% | 98 / 138 | 14.0 | 31 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +26.2% | -29.8% | 2025-04-07 | 1.15 | 610 | 48% | +14.9% | -0.9% | 13% | 1% | 127 / 173 | 15.6 | 31 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +25.9% | -28.6% | 2025-04-07 | 1.18 | 610 | 48% | +14.9% | -0.9% | 13% | 1% | 127 / 173 | 15.6 | 31 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +25.0% | -30.0% | 2025-04-07 | 1.13 | 610 | 48% | +14.9% | -0.8% | 13% | 2% | 127 / 173 | 15.6 | 31 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.1% | -32.2% | 2026-11-20 | 1.08 | 570 | 45% | +12.1% | -2.6% | 12% | 0% | 118 / 161 | 13.6 | 31 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.5% | -26.9% | 2021-05-13 | 1.15 | 610 | 48% | +14.9% | -0.9% | 13% | 1% | 127 / 173 | 15.6 | 31 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +18.9% | -30.8% | 2019-03-06 | 1.03 | 610 | 48% | +14.9% | -0.9% | 13% | 1% | 127 / 173 | 15.6 | 31 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.7% | -31.0% | 2009-07-08 | 1.07 | 610 | 48% | +14.9% | -0.9% | 13% | 1% | 127 / 173 | 15.6 | 31 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.1% | -48.8% | 2009-07-08 | 1.00 | 610 | 48% | +14.9% | -0.9% | 13% | 1% | 127 / 173 | 15.6 | 31 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.3% | -28.8% | 2025-04-07 | 1.35 | 852 | 50% | +17.3% | -0.3% | 13% | 1% | 117 / 160 | 20.1 | 31 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +29.6% | -30.0% | 2025-04-07 | 1.31 | 852 | 50% | +16.9% | -0.2% | 14% | 1% | 117 / 160 | 20.1 | 31 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +40.1% | -28.8% | 2025-04-07 | 1.47 | 852 | 50% | +17.3% | -0.3% | 13% | 1% | 117 / 160 | 20.1 | 31 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +38.2% | -30.0% | 2025-04-07 | 1.40 | 852 | 50% | +16.9% | -0.2% | 14% | 1% | 117 / 160 | 20.1 | 31 |
| G13.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +25.5% | -28.8% | 2025-04-07 | 1.14 | 716 | 47% | +14.1% | -2.0% | 12% | 2% | 130 / 175 | 18.4 | 31 |
| G13.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +24.8% | -27.3% | 2025-04-07 | 1.15 | 716 | 47% | +14.1% | -2.0% | 12% | 2% | 130 / 175 | 18.4 | 31 |
| G13.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +23.1% | -28.1% | 2025-04-08 | 1.10 | 726 | 45% | +12.0% | -2.7% | 11% | 0% | 116 / 160 | 17.1 | 31 |
| G13.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.2% | -30.5% | 2025-04-07 | 1.05 | 588 | 46% | +11.5% | -1.8% | 10% | 1% | 117 / 155 | 13.4 | 31 |
| G13.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +23.8% | -30.1% | 2011-11-25 | 1.06 | 588 | 46% | +11.5% | -1.8% | 10% | 1% | 117 / 155 | 13.4 | 31 |
| G13.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.1% | -32.0% | 2011-11-25 | 1.02 | 545 | 47% | +11.1% | -1.8% | 11% | 1% | 117 / 153 | 12.3 | 31 |
| G13.U100.G67 | month-end | Caution/Exit | drift | storm | +25.3% | -29.3% | 2025-04-07 | 1.12 | 646 | 46% | +16.1% | -1.8% | 13% | 1% | 151 / 190 | 18.1 | 31 |
| G13.U100.G67 | month-end | Caution/Exit | monthly EW | storm | +24.2% | -27.2% | 2025-04-07 | 1.11 | 646 | 46% | +16.1% | -1.8% | 13% | 1% | 151 / 190 | 18.1 | 31 |
| G13.U100.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +24.6% | -28.6% | 2025-04-07 | 1.11 | 653 | 45% | +14.2% | -1.8% | 13% | 1% | 122 / 173 | 16.9 | 31 |
| G13.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +21.3% | -27.3% | 2018-12-24 | 1.10 | 646 | 46% | +16.1% | -1.8% | 13% | 1% | 151 / 190 | 18.1 | 31 |
| G13.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.1% | -31.9% | 2019-03-06 | 0.99 | 646 | 46% | +16.1% | -1.8% | 13% | 1% | 151 / 190 | 18.1 | 31 |
| G13.U100.G67 | month-end | Caution/Exit | monthly EW | trend half | +20.6% | -31.2% | 2009-07-08 | 1.02 | 646 | 46% | +16.1% | -1.8% | 13% | 1% | 151 / 190 | 18.1 | 31 |
| G13.U100.G67 | month-end | Caution/Exit | monthly EW | none | +22.5% | -52.5% | 2008-10-27 | 0.94 | 646 | 46% | +16.1% | -1.8% | 13% | 1% | 151 / 190 | 18.1 | 31 |
| G12.Q75.G67 | daily | Caution/Exit | drift | storm | +24.1% | -43.9% | 2026-11-20 | 1.09 | 1237 | 36% | +7.6% | -2.7% | 8% | 0% | 53 / 93 | 16.8 | 28 |
| G12.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +23.7% | -42.0% | 2026-11-20 | 1.11 | 1237 | 36% | +7.6% | -2.7% | 8% | 0% | 53 / 93 | 16.8 | 28 |
| G12.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.8% | -40.5% | 2026-11-20 | 1.11 | 1085 | 38% | +8.1% | -2.3% | 8% | 0% | 69 / 100 | 16.0 | 28 |
| G12.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.6% | -35.0% | 2026-11-20 | 1.17 | 726 | 43% | +12.5% | -2.8% | 12% | 1% | 97 / 138 | 14.8 | 28 |
| G12.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.1% | -32.7% | 2026-11-20 | 1.20 | 726 | 43% | +12.5% | -2.8% | 12% | 1% | 97 / 138 | 14.8 | 28 |
| G12.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.3% | -33.5% | 2026-03-30 | 1.13 | 652 | 42% | +10.8% | -3.3% | 11% | 0% | 96 / 137 | 13.3 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +26.1% | -33.7% | 2026-11-20 | 1.15 | 589 | 46% | +15.5% | -2.6% | 14% | 2% | 118 / 170 | 14.8 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +25.8% | -31.0% | 2026-11-20 | 1.18 | 589 | 46% | +15.5% | -2.6% | 14% | 2% | 118 / 170 | 14.8 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +24.7% | -30.6% | 2026-11-20 | 1.12 | 589 | 46% | +15.5% | -2.4% | 13% | 2% | 118 / 170 | 14.8 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.0% | -37.6% | 2026-11-20 | 1.07 | 549 | 44% | +13.2% | -2.8% | 12% | 1% | 112 / 161 | 13.1 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.9% | -28.4% | 2026-11-20 | 1.17 | 589 | 46% | +15.5% | -2.6% | 14% | 2% | 118 / 170 | 14.8 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.8% | -38.3% | 2019-10-08 | 1.07 | 589 | 46% | +15.5% | -2.6% | 14% | 2% | 118 / 170 | 14.8 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.6% | -32.5% | 2009-07-08 | 1.06 | 589 | 46% | +15.5% | -2.6% | 14% | 2% | 118 / 170 | 14.8 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +23.0% | -51.2% | 2009-07-08 | 0.96 | 589 | 46% | +15.5% | -2.6% | 14% | 2% | 118 / 170 | 14.8 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +29.3% | -28.7% | 2025-04-07 | 1.32 | 837 | 48% | +17.7% | -0.9% | 14% | 1% | 112 / 159 | 19.7 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +28.5% | -30.0% | 2025-04-07 | 1.28 | 837 | 48% | +17.3% | -0.9% | 14% | 1% | 112 / 159 | 19.7 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.4% | -28.7% | 2025-04-07 | 1.46 | 837 | 48% | +17.7% | -0.9% | 14% | 1% | 112 / 159 | 19.7 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +37.4% | -30.0% | 2025-04-07 | 1.40 | 837 | 48% | +17.3% | -0.9% | 14% | 1% | 112 / 159 | 19.7 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.0% | -34.9% | 2026-11-20 | 1.19 | 694 | 47% | +15.8% | -1.6% | 13% | 2% | 127 / 176 | 18.0 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.3% | -31.5% | 2026-11-20 | 1.21 | 694 | 47% | +15.8% | -1.6% | 13% | 2% | 127 / 176 | 18.0 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +24.7% | -32.7% | 2026-11-20 | 1.16 | 696 | 46% | +13.7% | -2.1% | 12% | 1% | 118 / 164 | 16.8 | 28 |
| G12.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.0% | -41.8% | 2026-11-20 | 1.09 | 560 | 46% | +13.9% | -1.9% | 12% | 1% | 118 / 162 | 13.3 | 28 |
| G12.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.5% | -39.8% | 2026-11-20 | 1.10 | 560 | 46% | +13.9% | -1.9% | 12% | 1% | 118 / 162 | 13.3 | 28 |
| G12.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.2% | -38.3% | 2026-11-20 | 1.08 | 525 | 48% | +13.3% | -0.9% | 12% | 1% | 118 / 159 | 12.4 | 28 |
| G12.Q75.G67 | month-end | Caution/Exit | drift | storm | +27.8% | -33.8% | 2026-11-20 | 1.21 | 614 | 47% | +17.6% | -2.0% | 14% | 2% | 151 / 193 | 17.5 | 28 |
| G12.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +26.5% | -31.6% | 2026-11-20 | 1.20 | 614 | 47% | +17.6% | -2.0% | 14% | 2% | 151 / 193 | 17.5 | 28 |
| G12.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +26.9% | -30.9% | 2026-11-20 | 1.20 | 620 | 46% | +15.7% | -1.7% | 13% | 1% | 123 / 178 | 16.5 | 28 |
| G12.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.5% | -29.0% | 2026-11-20 | 1.19 | 614 | 47% | +17.6% | -2.0% | 14% | 2% | 151 / 193 | 17.5 | 28 |
| G12.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.3% | -32.6% | 2019-10-02 | 1.09 | 614 | 47% | +17.6% | -2.0% | 14% | 2% | 151 / 193 | 17.5 | 28 |
| G12.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +22.5% | -32.7% | 2009-07-08 | 1.10 | 614 | 47% | +17.6% | -2.0% | 14% | 2% | 151 / 193 | 17.5 | 28 |
| G12.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +24.0% | -54.6% | 2008-10-27 | 0.99 | 614 | 47% | +17.6% | -2.0% | 14% | 2% | 151 / 193 | 17.5 | 28 |
| G12.U100.G67 | daily | Caution/Exit | drift | storm | +23.7% | -35.1% | 2026-11-20 | 1.08 | 1234 | 34% | +6.6% | -3.1% | 7% | 0% | 46 / 89 | 16.2 | 28 |
| G12.U100.G67 | daily | Caution/Exit | monthly EW | storm | +23.3% | -32.9% | 2026-11-20 | 1.08 | 1234 | 34% | +6.6% | -3.1% | 7% | 0% | 46 / 89 | 16.2 | 28 |
| G12.U100.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +22.8% | -30.1% | 2025-04-11 | 1.07 | 1091 | 35% | +6.9% | -2.7% | 7% | 0% | 62 / 95 | 15.3 | 28 |
| G12.U100.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.6% | -29.5% | 2023-02-21 | 1.18 | 711 | 43% | +11.2% | -2.5% | 11% | 1% | 98 / 138 | 14.4 | 28 |
| G12.U100.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.5% | -28.7% | 2023-02-21 | 1.21 | 711 | 43% | +11.2% | -2.5% | 11% | 1% | 98 / 138 | 14.4 | 28 |
| G12.U100.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.9% | -30.2% | 2026-03-30 | 1.12 | 635 | 42% | +10.0% | -3.1% | 11% | 0% | 98 / 135 | 12.8 | 28 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +26.8% | -29.3% | 2025-04-07 | 1.16 | 576 | 48% | +14.9% | -1.2% | 13% | 1% | 126 / 170 | 14.5 | 28 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.6% | -27.9% | 2021-05-13 | 1.19 | 576 | 48% | +14.9% | -1.2% | 13% | 1% | 126 / 170 | 14.5 | 28 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +25.5% | -29.3% | 2025-04-07 | 1.14 | 576 | 48% | +14.9% | -1.0% | 13% | 2% | 126 / 170 | 14.5 | 28 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.1% | -31.6% | 2026-03-30 | 1.11 | 537 | 45% | +11.9% | -2.7% | 12% | 0% | 112 / 158 | 12.6 | 28 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.1% | -27.9% | 2021-05-13 | 1.16 | 576 | 48% | +14.9% | -1.2% | 13% | 1% | 126 / 170 | 14.5 | 28 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.4% | -30.8% | 2019-03-06 | 1.04 | 576 | 48% | +14.9% | -1.2% | 13% | 1% | 126 / 170 | 14.5 | 28 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.4% | -31.0% | 2009-07-08 | 1.09 | 576 | 48% | +14.9% | -1.2% | 13% | 1% | 126 / 170 | 14.5 | 28 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.9% | -48.8% | 2009-07-08 | 1.02 | 576 | 48% | +14.9% | -1.2% | 13% | 1% | 126 / 170 | 14.5 | 28 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.5% | -27.9% | 2025-04-07 | 1.35 | 822 | 50% | +17.4% | -0.3% | 13% | 1% | 114 / 158 | 19.2 | 28 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +29.7% | -29.4% | 2025-04-07 | 1.31 | 822 | 49% | +17.0% | -0.3% | 14% | 1% | 114 / 158 | 19.2 | 28 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +40.4% | -28.1% | 2010-07-02 | 1.47 | 822 | 50% | +17.4% | -0.3% | 13% | 1% | 114 / 158 | 19.2 | 28 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +38.3% | -29.4% | 2025-04-07 | 1.40 | 822 | 49% | +17.0% | -0.3% | 14% | 1% | 114 / 158 | 19.2 | 28 |
| G12.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +26.0% | -29.6% | 2026-11-20 | 1.15 | 679 | 47% | +14.1% | -2.0% | 13% | 2% | 126 / 172 | 17.2 | 28 |
| G12.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +25.2% | -27.3% | 2025-04-07 | 1.16 | 679 | 47% | +14.1% | -2.0% | 13% | 2% | 126 / 172 | 17.2 | 28 |
| G12.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +23.7% | -29.2% | 2026-11-20 | 1.12 | 687 | 44% | +12.1% | -2.6% | 11% | 1% | 115 / 158 | 16.0 | 28 |
| G12.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.2% | -30.5% | 2025-04-07 | 1.04 | 552 | 45% | +11.0% | -2.3% | 10% | 1% | 116 / 152 | 12.4 | 28 |
| G12.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +23.9% | -30.1% | 2011-11-25 | 1.05 | 552 | 45% | +11.0% | -2.3% | 10% | 1% | 116 / 152 | 12.4 | 28 |
| G12.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +22.1% | -32.0% | 2011-11-25 | 0.98 | 511 | 46% | +10.5% | -2.3% | 11% | 1% | 115 / 150 | 11.4 | 28 |
| G12.U100.G67 | month-end | Caution/Exit | drift | storm | +26.0% | -30.9% | 2026-11-20 | 1.13 | 604 | 46% | +15.9% | -2.0% | 13% | 1% | 151 / 187 | 16.7 | 28 |
| G12.U100.G67 | month-end | Caution/Exit | monthly EW | storm | +24.7% | -28.9% | 2026-11-20 | 1.12 | 604 | 46% | +15.9% | -2.0% | 13% | 1% | 151 / 187 | 16.7 | 28 |
| G12.U100.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +25.2% | -28.8% | 2026-11-20 | 1.13 | 613 | 45% | +13.8% | -2.0% | 12% | 1% | 122 / 171 | 15.6 | 28 |
| G12.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +21.9% | -27.3% | 2018-12-24 | 1.11 | 604 | 46% | +15.9% | -2.0% | 13% | 1% | 151 / 187 | 16.7 | 28 |
| G12.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.8% | -31.9% | 2019-03-06 | 1.02 | 604 | 46% | +15.9% | -2.0% | 13% | 1% | 151 / 187 | 16.7 | 28 |
| G12.U100.G67 | month-end | Caution/Exit | monthly EW | trend half | +21.3% | -31.2% | 2009-07-08 | 1.04 | 604 | 46% | +15.9% | -2.0% | 13% | 1% | 151 / 187 | 16.7 | 28 |
| G12.U100.G67 | month-end | Caution/Exit | monthly EW | none | +23.2% | -52.5% | 2008-10-27 | 0.96 | 604 | 46% | +15.9% | -2.0% | 13% | 1% | 151 / 187 | 16.7 | 28 |
| G11.Q75.G67 | daily | Caution/Exit | drift | storm | +25.3% | -42.8% | 2026-11-20 | 1.13 | 1172 | 36% | +7.9% | -2.7% | 8% | 0% | 52 / 93 | 16.0 | 26 |
| G11.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +24.8% | -41.3% | 2026-11-20 | 1.14 | 1172 | 36% | +7.9% | -2.7% | 8% | 0% | 52 / 93 | 16.0 | 26 |
| G11.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.9% | -39.1% | 2026-11-20 | 1.14 | 1035 | 38% | +8.3% | -2.4% | 8% | 0% | 64 / 100 | 15.3 | 26 |
| G11.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.1% | -34.3% | 2026-11-20 | 1.21 | 673 | 44% | +13.4% | -2.6% | 12% | 0% | 97 / 140 | 14.0 | 26 |
| G11.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.7% | -32.4% | 2011-10-03 | 1.23 | 673 | 44% | +13.4% | -2.6% | 12% | 0% | 97 / 140 | 14.0 | 26 |
| G11.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -30.5% | 2025-04-07 | 1.17 | 603 | 43% | +11.8% | -3.1% | 12% | 0% | 98 / 140 | 12.7 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.2% | -33.1% | 2026-11-20 | 1.17 | 549 | 47% | +16.6% | -1.6% | 15% | 2% | 123 / 174 | 14.1 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.8% | -30.1% | 2026-11-20 | 1.20 | 549 | 47% | +16.6% | -1.6% | 15% | 2% | 123 / 174 | 14.1 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +25.8% | -29.9% | 2026-11-20 | 1.15 | 549 | 47% | +16.6% | -1.3% | 14% | 2% | 123 / 174 | 14.1 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.3% | -35.8% | 2026-11-20 | 1.10 | 507 | 45% | +14.4% | -2.6% | 13% | 1% | 115 / 166 | 12.5 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.8% | -28.1% | 2019-10-08 | 1.18 | 549 | 47% | +16.6% | -1.6% | 15% | 2% | 123 / 174 | 14.1 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.5% | -39.6% | 2019-10-08 | 1.08 | 549 | 47% | +16.6% | -1.6% | 15% | 2% | 123 / 174 | 14.1 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.6% | -32.5% | 2009-07-08 | 1.09 | 549 | 47% | +16.6% | -1.6% | 15% | 2% | 123 / 174 | 14.1 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.2% | -51.2% | 2009-07-08 | 0.99 | 549 | 47% | +16.6% | -1.6% | 15% | 2% | 123 / 174 | 14.1 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +29.8% | -29.0% | 2025-04-07 | 1.33 | 805 | 49% | +18.2% | -0.7% | 14% | 1% | 112 / 160 | 19.0 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +29.1% | -30.1% | 2025-04-07 | 1.29 | 805 | 49% | +17.8% | -0.6% | 14% | 1% | 112 / 160 | 19.0 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.9% | -29.0% | 2025-04-07 | 1.47 | 805 | 49% | +18.2% | -0.7% | 14% | 1% | 112 / 160 | 19.0 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +37.9% | -30.1% | 2025-04-07 | 1.40 | 805 | 49% | +17.8% | -0.6% | 14% | 1% | 112 / 160 | 19.0 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.8% | -34.5% | 2026-11-20 | 1.21 | 655 | 47% | +16.4% | -1.7% | 14% | 2% | 126 / 177 | 17.1 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.0% | -31.3% | 2026-11-20 | 1.23 | 655 | 47% | +16.4% | -1.7% | 14% | 2% | 126 / 177 | 17.1 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -33.6% | 2026-11-20 | 1.19 | 656 | 46% | +14.2% | -1.9% | 12% | 1% | 117 / 165 | 15.9 | 26 |
| G11.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.1% | -38.8% | 2026-11-20 | 1.09 | 522 | 47% | +14.1% | -2.1% | 12% | 1% | 118 / 161 | 12.5 | 26 |
| G11.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.8% | -37.2% | 2026-11-20 | 1.09 | 522 | 47% | +14.1% | -2.1% | 12% | 1% | 118 / 161 | 12.5 | 26 |
| G11.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.3% | -35.4% | 2026-11-05 | 1.08 | 492 | 48% | +13.4% | -1.2% | 13% | 1% | 118 / 159 | 11.6 | 26 |
| G11.Q75.G67 | month-end | Caution/Exit | drift | storm | +29.9% | -34.5% | 2026-11-20 | 1.27 | 578 | 47% | +18.4% | -1.9% | 14% | 2% | 151 / 191 | 16.6 | 26 |
| G11.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +28.3% | -33.1% | 2026-11-20 | 1.26 | 578 | 47% | +18.4% | -1.9% | 14% | 2% | 151 / 191 | 16.6 | 26 |
| G11.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.0% | -32.9% | 2026-11-20 | 1.23 | 583 | 46% | +16.4% | -1.8% | 14% | 2% | 123 / 177 | 15.5 | 26 |
| G11.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.2% | -30.4% | 2026-11-20 | 1.26 | 578 | 47% | +18.4% | -1.9% | 14% | 2% | 151 / 191 | 16.6 | 26 |
| G11.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.9% | -32.2% | 2019-10-22 | 1.15 | 578 | 47% | +18.4% | -1.9% | 14% | 2% | 151 / 191 | 16.6 | 26 |
| G11.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +23.7% | -34.1% | 2022-06-14 | 1.14 | 578 | 47% | +18.4% | -1.9% | 14% | 2% | 151 / 191 | 16.6 | 26 |
| G11.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +24.9% | -51.7% | 2008-10-27 | 1.01 | 578 | 47% | +18.4% | -1.9% | 14% | 2% | 151 / 191 | 16.6 | 26 |
| G11.U100.G67 | daily | Caution/Exit | drift | storm | +25.0% | -34.9% | 2026-11-20 | 1.10 | 1148 | 34% | +7.0% | -3.0% | 7% | 0% | 44 / 89 | 15.0 | 26 |
| G11.U100.G67 | daily | Caution/Exit | monthly EW | storm | +24.5% | -32.9% | 2026-11-20 | 1.11 | 1148 | 34% | +7.0% | -3.0% | 7% | 0% | 44 / 89 | 15.0 | 26 |
| G11.U100.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.6% | -29.8% | 2023-02-21 | 1.12 | 1008 | 36% | +7.5% | -2.6% | 7% | 0% | 60 / 96 | 14.3 | 26 |
| G11.U100.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.7% | -33.6% | 2023-02-21 | 1.19 | 655 | 43% | +11.9% | -2.7% | 12% | 0% | 98 / 138 | 13.4 | 26 |
| G11.U100.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.6% | -32.8% | 2023-02-21 | 1.22 | 655 | 43% | +11.9% | -2.7% | 12% | 0% | 98 / 138 | 13.4 | 26 |
| G11.U100.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.6% | -32.9% | 2023-02-21 | 1.12 | 580 | 42% | +10.8% | -3.3% | 12% | 0% | 98 / 137 | 12.0 | 26 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.9% | -28.9% | 2025-04-07 | 1.18 | 527 | 48% | +16.0% | -1.0% | 14% | 1% | 125 / 172 | 13.4 | 26 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.6% | -27.5% | 2021-05-13 | 1.21 | 527 | 48% | +16.0% | -1.0% | 14% | 1% | 125 / 172 | 13.4 | 26 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +26.5% | -28.7% | 2025-04-07 | 1.16 | 527 | 48% | +16.0% | -1.1% | 14% | 2% | 125 / 172 | 13.4 | 26 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.4% | -34.0% | 2026-11-20 | 1.09 | 485 | 45% | +13.1% | -2.6% | 13% | 0% | 118 / 161 | 11.6 | 26 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.2% | -27.5% | 2021-05-13 | 1.19 | 527 | 48% | +16.0% | -1.0% | 14% | 1% | 125 / 172 | 13.4 | 26 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.4% | -32.8% | 2019-03-06 | 1.07 | 527 | 48% | +16.0% | -1.0% | 14% | 1% | 125 / 172 | 13.4 | 26 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.3% | -33.1% | 2022-07-14 | 1.11 | 527 | 48% | +16.0% | -1.0% | 14% | 1% | 125 / 172 | 13.4 | 26 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +25.8% | -48.8% | 2009-07-08 | 1.03 | 527 | 48% | +16.0% | -1.0% | 14% | 1% | 125 / 172 | 13.4 | 26 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +31.4% | -27.9% | 2025-04-07 | 1.36 | 780 | 50% | +17.9% | -0.4% | 14% | 1% | 111 / 157 | 18.1 | 26 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.4% | -29.3% | 2025-04-07 | 1.31 | 780 | 49% | +17.5% | -0.5% | 14% | 1% | 111 / 157 | 18.1 | 26 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +41.3% | -27.9% | 2025-04-07 | 1.47 | 780 | 50% | +17.9% | -0.4% | 14% | 1% | 111 / 157 | 18.1 | 26 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +38.8% | -29.5% | 2010-07-02 | 1.39 | 780 | 49% | +17.5% | -0.5% | 14% | 1% | 111 / 157 | 18.1 | 26 |
| G11.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.4% | -28.9% | 2025-04-07 | 1.17 | 626 | 47% | +15.0% | -1.8% | 13% | 2% | 126 / 173 | 16.0 | 26 |
| G11.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.7% | -27.3% | 2025-04-07 | 1.19 | 626 | 47% | +15.0% | -1.8% | 13% | 2% | 126 / 173 | 16.0 | 26 |
| G11.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +24.9% | -28.4% | 2026-11-20 | 1.13 | 631 | 44% | +12.8% | -2.6% | 12% | 1% | 115 / 159 | 14.8 | 26 |
| G11.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.4% | -32.0% | 2011-12-19 | 1.06 | 511 | 47% | +11.8% | -2.0% | 11% | 1% | 117 / 154 | 11.8 | 26 |
| G11.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.2% | -31.7% | 2011-12-19 | 1.08 | 511 | 47% | +11.8% | -2.0% | 11% | 1% | 117 / 154 | 11.8 | 26 |
| G11.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.9% | -33.5% | 2011-11-25 | 1.01 | 473 | 48% | +11.4% | -1.8% | 11% | 1% | 118 / 152 | 10.9 | 26 |
| G11.U100.G67 | month-end | Caution/Exit | drift | storm | +27.7% | -31.1% | 2026-11-20 | 1.17 | 562 | 45% | +16.6% | -2.3% | 13% | 2% | 151 / 188 | 15.6 | 26 |
| G11.U100.G67 | month-end | Caution/Exit | monthly EW | storm | +26.3% | -29.1% | 2026-11-20 | 1.16 | 562 | 45% | +16.6% | -2.3% | 13% | 2% | 151 / 188 | 15.6 | 26 |
| G11.U100.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.5% | -29.0% | 2026-11-20 | 1.19 | 568 | 44% | +14.5% | -2.3% | 13% | 1% | 122 / 172 | 14.6 | 26 |
| G11.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.4% | -27.3% | 2018-12-24 | 1.16 | 562 | 45% | +16.6% | -2.3% | 13% | 2% | 151 / 188 | 15.6 | 26 |
| G11.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.2% | -32.3% | 2019-03-06 | 1.06 | 562 | 45% | +16.6% | -2.3% | 13% | 2% | 151 / 188 | 15.6 | 26 |
| G11.U100.G67 | month-end | Caution/Exit | monthly EW | trend half | +22.2% | -35.6% | 2022-06-14 | 1.06 | 562 | 45% | +16.6% | -2.3% | 13% | 2% | 151 / 188 | 15.6 | 26 |
| G11.U100.G67 | month-end | Caution/Exit | monthly EW | none | +23.7% | -52.5% | 2008-10-27 | 0.96 | 562 | 45% | +16.6% | -2.3% | 13% | 2% | 151 / 188 | 15.6 | 26 |
| S&P 500 | | | | | +8.7% | -53.9% | 2009-03-09 | 0.52 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | G15.U100.G67 | G14.Q75.G67 | G14.U100.G67 | G13.Q75.G67 | G13.U100.G67 | G12.Q75.G67 | G12.U100.G67 | G11.Q75.G67 | G11.U100.G67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -38.5% |
| 2009 | +24.0% | +20.5% | +25.0% | +20.4% | +35.3% | +34.7% | +37.0% | +34.7% | +37.0% | +36.5% | +23.5% |
| 2010 | +47.1% | +46.5% | +44.0% | +45.7% | +44.7% | +47.5% | +44.1% | +48.3% | +48.3% | +51.7% | +12.8% |
| 2011 | +5.1% | +0.9% | +2.8% | +2.2% | -0.0% | +1.9% | -0.0% | +2.3% | +0.3% | -2.6% | -0.0% |
| 2012 | +19.7% | +16.2% | +16.6% | +14.1% | +12.1% | +11.9% | +14.7% | +4.9% | +14.9% | +8.7% | +13.4% |
| 2013 | +52.3% | +55.8% | +52.1% | +56.5% | +53.9% | +57.5% | +54.4% | +54.1% | +55.5% | +54.3% | +29.6% |
| 2014 | +35.0% | +23.7% | +35.7% | +22.9% | +33.1% | +25.2% | +31.6% | +24.5% | +35.6% | +28.2% | +11.4% |
| 2015 | +17.4% | +18.4% | +17.7% | +19.9% | +15.6% | +19.2% | +14.2% | +19.1% | +17.1% | +18.5% | -0.7% |
| 2016 | +8.2% | +13.2% | +6.6% | +13.2% | +6.7% | +11.6% | +9.4% | +12.7% | +7.1% | +15.9% | +9.5% |
| 2017 | +71.0% | +61.0% | +71.4% | +61.9% | +71.3% | +62.2% | +75.7% | +67.1% | +82.7% | +67.0% | +19.4% |
| 2018 | +14.1% | +16.4% | +14.5% | +16.3% | +17.7% | +20.7% | +17.6% | +21.4% | +16.5% | +21.2% | -6.2% |
| 2019 | +34.9% | +34.4% | +37.2% | +37.4% | +35.6% | +40.5% | +34.0% | +41.6% | +32.8% | +44.9% | +28.9% |
| 2020 | +88.0% | +76.7% | +92.4% | +78.3% | +98.9% | +75.8% | +102.4% | +87.4% | +102.0% | +94.8% | +16.3% |
| 2021 | +32.8% | +32.6% | +32.1% | +34.3% | +32.7% | +32.4% | +31.4% | +33.6% | +30.6% | +32.5% | +26.9% |
| 2022 | -14.4% | -14.5% | -14.7% | -14.8% | -15.7% | -15.4% | -15.8% | -15.3% | -15.9% | -15.6% | -19.4% |
| 2023 | +37.8% | +43.0% | +37.7% | +43.4% | +37.3% | +44.3% | +43.0% | +45.5% | +43.0% | +45.3% | +24.2% |
| 2024 | +36.3% | +49.7% | +39.2% | +51.6% | +36.9% | +51.0% | +36.5% | +51.9% | +38.9% | +53.4% | +23.3% |
| 2025 | +20.0% | +16.5% | +14.4% | +16.6% | +11.0% | +12.7% | +9.4% | +13.4% | +9.7% | +13.7% | +16.4% |
| 2026 | +16.5% | +13.6% | +7.5% | +14.8% | +9.2% | +6.0% | +7.3% | +9.4% | +12.8% | +11.9% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | G15.U100.G67 | G14.Q75.G67 | G14.U100.G67 | G13.Q75.G67 | G13.U100.G67 | G12.Q75.G67 | G12.U100.G67 | G11.Q75.G67 | G11.U100.G67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -5.2% | -6.4% | -4.9% | -6.2% | -4.9% | -6.5% | -5.1% | -6.5% | -5.0% | -6.5% | -38.5% |
| 2009 | +38.8% | +32.1% | +38.9% | +29.0% | +35.1% | +30.8% | +35.1% | +32.0% | +50.0% | +34.4% | +23.5% |
| 2010 | +46.4% | +45.3% | +45.8% | +40.5% | +41.4% | +41.3% | +41.3% | +41.8% | +46.5% | +48.0% | +12.8% |
| 2011 | +8.8% | +2.1% | +11.6% | -0.1% | +10.7% | -0.2% | +3.2% | -0.8% | +6.1% | -1.9% | -0.0% |
| 2012 | +24.7% | +19.1% | +23.4% | +15.1% | +20.4% | +17.3% | +22.3% | +21.4% | +23.3% | +17.2% | +13.4% |
| 2013 | +46.2% | +58.9% | +43.4% | +61.2% | +46.6% | +51.9% | +46.0% | +50.3% | +45.7% | +47.9% | +29.6% |
| 2014 | +33.3% | +21.2% | +37.3% | +24.0% | +36.3% | +22.5% | +34.8% | +22.5% | +37.2% | +24.3% | +11.4% |
| 2015 | +17.1% | +15.9% | +17.2% | +16.3% | +16.6% | +16.7% | +17.4% | +18.9% | +17.6% | +19.6% | -0.7% |
| 2016 | +7.9% | +6.6% | +7.9% | +6.6% | +9.6% | +6.6% | +8.2% | +9.3% | +10.5% | +13.3% | +9.5% |
| 2017 | +64.6% | +53.3% | +63.1% | +55.0% | +65.2% | +55.1% | +69.7% | +58.5% | +77.0% | +58.7% | +19.4% |
| 2018 | +10.9% | +14.8% | +12.2% | +15.8% | +15.2% | +16.7% | +17.2% | +17.9% | +15.9% | +19.6% | -6.2% |
| 2019 | +30.8% | +39.0% | +33.5% | +41.7% | +37.3% | +42.4% | +39.8% | +42.0% | +37.7% | +49.4% | +28.9% |
| 2020 | +89.1% | +75.3% | +91.9% | +77.3% | +91.2% | +79.5% | +96.6% | +75.9% | +99.1% | +84.5% | +16.3% |
| 2021 | +31.9% | +27.7% | +31.8% | +27.5% | +29.4% | +24.6% | +29.3% | +26.2% | +28.1% | +27.1% | +26.9% |
| 2022 | -13.6% | -14.8% | -14.6% | -14.8% | -15.1% | -15.3% | -15.2% | -15.4% | -15.7% | -15.4% | -19.4% |
| 2023 | +41.4% | +41.4% | +43.1% | +42.9% | +50.2% | +45.9% | +51.9% | +50.3% | +50.0% | +53.1% | +24.2% |
| 2024 | +47.9% | +52.5% | +49.0% | +55.3% | +49.0% | +54.9% | +44.1% | +54.8% | +47.3% | +54.5% | +23.3% |
| 2025 | +23.2% | +18.2% | +18.2% | +15.4% | +15.4% | +15.6% | +11.8% | +13.3% | +11.6% | +10.8% | +16.4% |
| 2026 | +8.0% | +10.1% | +1.3% | +9.1% | +5.6% | +2.2% | +3.6% | +0.1% | +7.7% | +7.5% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | G15.U100.G67 | G14.Q75.G67 | G14.U100.G67 | G13.Q75.G67 | G13.U100.G67 | G12.Q75.G67 | G12.U100.G67 | G11.Q75.G67 | G11.U100.G67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -38.5% |
| 2009 | +24.1% | +20.8% | +25.1% | +20.9% | +35.1% | +34.4% | +36.8% | +34.4% | +36.8% | +36.3% | +23.5% |
| 2010 | +47.2% | +47.1% | +44.3% | +46.3% | +45.2% | +48.0% | +44.6% | +48.8% | +48.7% | +51.8% | +12.8% |
| 2011 | +6.5% | +0.8% | +3.2% | +2.1% | +0.3% | +1.6% | +0.4% | +2.0% | +0.9% | -2.7% | -0.0% |
| 2012 | +20.5% | +15.9% | +17.5% | +14.0% | +13.5% | +12.0% | +15.9% | +5.0% | +16.2% | +8.8% | +13.4% |
| 2013 | +55.1% | +55.6% | +55.5% | +56.2% | +57.9% | +57.3% | +58.5% | +54.1% | +59.9% | +54.7% | +29.6% |
| 2014 | +39.6% | +29.6% | +40.8% | +29.5% | +38.5% | +32.2% | +37.2% | +32.1% | +41.5% | +35.9% | +11.4% |
| 2015 | +18.2% | +19.8% | +18.6% | +21.1% | +16.9% | +20.6% | +15.9% | +20.8% | +18.9% | +20.6% | -0.7% |
| 2016 | +6.0% | +10.6% | +4.5% | +10.7% | +4.6% | +9.2% | +6.5% | +9.5% | +4.5% | +12.4% | +9.5% |
| 2017 | +72.5% | +63.0% | +73.4% | +64.2% | +73.4% | +64.5% | +77.3% | +69.2% | +83.1% | +69.2% | +19.4% |
| 2018 | +14.2% | +16.1% | +14.4% | +17.1% | +17.4% | +21.2% | +17.7% | +21.9% | +16.6% | +21.9% | -6.2% |
| 2019 | +33.7% | +34.1% | +36.0% | +36.9% | +34.4% | +40.0% | +32.3% | +41.1% | +31.4% | +44.1% | +28.9% |
| 2020 | +94.6% | +80.9% | +99.2% | +83.0% | +106.9% | +79.9% | +106.9% | +91.7% | +106.2% | +99.5% | +16.3% |
| 2021 | +32.4% | +32.3% | +32.0% | +34.4% | +32.8% | +32.3% | +31.3% | +33.6% | +30.5% | +32.0% | +26.9% |
| 2022 | -14.8% | -15.0% | -15.0% | -15.1% | -15.9% | -15.8% | -16.0% | -15.7% | -16.2% | -16.1% | -19.4% |
| 2023 | +36.5% | +42.6% | +36.3% | +43.0% | +35.9% | +44.0% | +41.7% | +45.2% | +41.7% | +46.0% | +24.2% |
| 2024 | +34.9% | +47.6% | +38.4% | +49.5% | +35.5% | +49.5% | +35.3% | +50.3% | +37.4% | +51.8% | +23.3% |
| 2025 | +18.5% | +14.9% | +12.8% | +14.9% | +9.3% | +10.9% | +7.1% | +11.3% | +7.5% | +11.3% | +16.4% |
| 2026 | +16.0% | +11.9% | +8.7% | +13.7% | +10.6% | +5.8% | +8.0% | +8.5% | +13.3% | +11.3% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +2.4% | +36.0% | +124.5% | +37.5% | +57.5% |  | +51.6% |
| G15.Q75.G67 | daily | monthly EW | storm | +2.6% | +37.4% | +122.1% | +39.2% | +55.1% |  | +51.3% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +25.5% | +35.1% | +138.9% | +37.3% | +58.0% |  | +59.0% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +26.0% | +36.3% | +133.2% | +37.8% | +55.0% |  | +57.7% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +17.0% | +42.0% | +134.0% | +36.9% | +59.3% |  | +57.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +16.8% | +43.1% | +127.1% | +38.2% | +58.3% |  | +56.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +4.5% | +38.2% | +125.0% | +38.4% | +55.6% |  | +52.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +16.0% | +53.2% | +125.7% | +36.4% | +56.5% |  | +57.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +15.8% | +52.3% | +123.0% | +36.4% | +53.3% |  | +56.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +16.0% | +51.9% | +117.8% | +48.6% | +37.3% |  | +54.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +13.2% | +50.1% | +123.0% | +45.7% | +45.9% |  | +55.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +13.4% | +45.2% | +129.7% | +45.0% | +57.0% |  | +58.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +13.4% | +44.0% | +123.2% | +45.0% | +54.8% |  | +56.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +12.8% | +42.0% | +127.2% | +40.9% | +51.6% |  | +54.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +16.7% | +26.8% | +96.6% | +36.3% | +41.9% |  | +43.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +16.5% | +12.0% | +69.5% | +34.3% | +26.5% |  | +31.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +17.5% | +30.2% | +106.0% | +35.0% | +46.3% |  | +47.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +17.3% | +50.7% | +148.5% | +42.8% | +68.0% |  | +65.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +25.2% | +19.0% | +77.1% | +31.2% | +32.6% |  | +37.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +27.4% | +23.7% | +94.4% | +39.3% | +29.8% |  | +42.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +28.4% | +19.0% | +70.5% | +29.4% | +32.6% |  | +36.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +8.1% | +17.7% | +93.9% | +37.4% | +30.4% |  | +37.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +32.7% | +78.0% | +207.0% | +52.2% | +98.0% |  | +93.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +38.2% | +55.8% | +132.8% | +32.8% | +72.3% |  | +66.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +34.1% | +56.8% | +132.2% | +33.9% | +63.2% |  | +64.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +16.8% | +42.6% | +102.8% | +38.2% | +50.3% |  | +50.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +16.8% | +50.7% | +117.1% | +38.2% | +51.8% |  | +54.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +16.8% | +62.2% | +142.6% | +38.2% | +70.0% |  | +66.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +16.8% | +59.5% | +132.2% | +38.2% | +53.0% |  | +59.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +16.8% | +71.5% | +158.8% | +38.2% | +71.3% |  | +71.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +16.8% | +64.5% | +151.3% | +38.2% | +75.4% |  | +69.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +16.8% | +52.9% | +125.7% | +38.2% | +46.4% |  | +56.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +16.8% | +73.7% | +147.6% | +38.2% | +64.8% |  | +68.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +16.8% | +75.7% | +161.3% | +38.2% | +62.7% |  | +70.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +16.8% | +75.8% | +156.9% | +38.2% | +69.5% |  | +71.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +46.6% | +43.1% | +127.1% | +38.0% | +58.3% |  | +62.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +46.6% | +78.0% | +207.0% | +38.0% | +98.0% |  | +93.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +16.8% | +78.0% | +207.0% | +38.2% | +98.0% |  | +87.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +32.7% | +43.1% | +127.1% | +52.2% | +58.3% |  | +62.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +32.7% | +43.1% | +127.1% | +83.4% | +58.3% |  | +68.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | -4.2% | +43.1% | +127.1% | +34.6% | +58.3% |  | +51.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +32.7% | +43.1% | +127.1% | +52.2% | +58.3% |  | +62.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +32.7% | +43.1% | +127.1% | +79.6% | +58.3% |  | +68.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +31.2% | +43.1% | +127.1% | +59.7% | +58.3% |  | +63.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +31.2% | +78.0% | +207.0% | +59.7% | +98.0% |  | +94.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +31.2% | +78.0% | +207.0% | +91.1% | +98.0% |  | +101.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -5.3% | +78.0% | +207.0% | +39.0% | +98.0% |  | +83.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +31.2% | +78.0% | +207.0% | +59.7% | +98.0% |  | +94.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +31.2% | +78.0% | +207.0% | +87.5% | +98.0% |  | +100.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +32.8% | +43.0% | +141.6% | +64.4% | +80.5% |  | +72.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +43.4% | +51.9% | +163.7% | +76.5% | +96.9% |  | +86.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +45.4% | +65.0% | +182.7% | +83.3% | +98.1% |  | +94.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +47.4% | +73.9% | +202.2% | +87.7% | +98.0% |  | +101.8% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +18.2% | +35.2% | +132.2% | +40.0% | +65.2% |  | +58.1% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +18.0% | +35.7% | +126.3% | +42.1% | +62.7% |  | +57.0% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +18.6% | +41.8% | +148.6% | +44.9% | +72.4% |  | +65.3% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +34.0% | +65.7% | +205.0% | +75.1% | +103.2% |  | +96.6% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +30.3% | +34.9% | +127.7% | +41.6% | +62.2% |  | +59.3% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +30.8% | +35.9% | +124.5% | +43.1% | +59.0% |  | +58.6% |
| G15.Q75.G67 | month-end | drift | storm | +30.5% | +38.3% | +138.1% | +40.4% | +62.5% |  | +62.0% |
| G15.Q75.G67 | month-end | monthly EW | storm | +30.5% | +38.9% | +127.4% | +41.1% | +57.6% |  | +59.1% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +28.6% | +21.6% | +97.5% | +39.9% | +42.4% |  | +46.0% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +26.6% | +6.2% | +70.9% | +38.5% | +28.0% |  | +34.1% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +30.5% | +24.6% | +108.1% | +41.5% | +47.1% |  | +50.3% |
| G15.Q75.G67 | month-end | monthly EW | none | +34.1% | +45.4% | +151.3% | +44.9% | +68.1% |  | +68.8% |
| G15.U100.G67 | daily | drift | storm | -3.1% | +59.3% | +119.0% | +39.9% | +47.1% |  | +52.5% |
| G15.U100.G67 | daily | monthly EW | storm | -3.5% | +58.9% | +114.0% | +40.4% | +46.3% |  | +51.2% |
| G15.U100.G67 | daily, 3-day confirmation | drift | storm | +22.4% | +45.9% | +123.1% | +40.7% | +47.6% |  | +55.9% |
| G15.U100.G67 | daily, 3-day confirmation | monthly EW | storm | +22.4% | +45.8% | +117.4% | +39.4% | +46.0% |  | +54.2% |
| G15.U100.G67 | daily, 5-day confirmation | drift | storm | +12.7% | +44.8% | +122.8% | +43.2% | +52.8% |  | +55.3% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | storm | +12.2% | +44.8% | +118.8% | +43.5% | +52.5% |  | +54.4% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +0.3% | +42.3% | +115.2% | +44.5% | +51.3% |  | +50.7% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +12.2% | +27.5% | +88.0% | +40.7% | +38.2% |  | +41.3% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +12.0% | +11.9% | +60.8% | +37.9% | +24.7% |  | +29.4% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | trend half | +13.0% | +31.5% | +98.8% | +36.7% | +42.0% |  | +44.4% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | none | +12.7% | +53.5% | +143.6% | +43.8% | +60.9% |  | +62.9% |
| G15.U100.G67 | daily, 5-day confirmation, list join | drift | storm | +12.5% | +48.2% | +120.8% | +43.3% | +58.7% |  | +56.7% |
| G15.U100.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +12.0% | +46.9% | +117.1% | +44.2% | +57.8% |  | +55.6% |
| G15.U100.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +23.7% | +63.0% | +108.0% | +35.7% | +40.4% |  | +54.2% |
| G15.U100.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +23.4% | +61.1% | +103.6% | +36.2% | +39.3% |  | +52.7% |
| G15.U100.G67 | month-end | drift | storm | +24.0% | +50.1% | +123.0% | +40.8% | +54.0% |  | +58.4% |
| G15.U100.G67 | month-end | monthly EW | storm | +23.7% | +48.4% | +114.1% | +41.2% | +50.5% |  | +55.6% |
| G15.U100.G67 | month-end | monthly EW | storm + trend half | +21.9% | +30.0% | +87.2% | +39.5% | +36.7% |  | +43.0% |
| G15.U100.G67 | month-end | monthly EW | storm + trend out | +20.0% | +13.3% | +63.0% | +37.6% | +23.7% |  | +31.5% |
| G15.U100.G67 | month-end | monthly EW | trend half | +23.7% | +33.5% | +99.2% | +39.5% | +40.6% |  | +47.3% |
| G15.U100.G67 | month-end | monthly EW | none | +27.1% | +56.3% | +141.2% | +43.1% | +59.2% |  | +65.4% |
| G14.Q75.G67 | daily | drift | storm | -2.3% | +38.3% | +127.1% | +34.6% | +53.7% |  | +50.3% |
| G14.Q75.G67 | daily | monthly EW | storm | -2.2% | +39.6% | +124.7% | +36.4% | +51.0% |  | +49.9% |
| G14.Q75.G67 | daily, 3-day confirmation | drift | storm | +21.1% | +36.6% | +142.8% | +40.7% | +37.4% |  | +55.7% |
| G14.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +21.5% | +37.7% | +136.6% | +41.5% | +33.8% |  | +54.2% |
| G14.Q75.G67 | daily, 5-day confirmation | drift | storm | +17.0% | +44.5% | +138.2% | +36.8% | +43.0% |  | +55.9% |
| G14.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +16.7% | +45.6% | +130.8% | +38.1% | +41.3% |  | +54.5% |
| G14.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +4.6% | +40.9% | +128.3% | +38.5% | +40.3% |  | +50.5% |
| G14.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +16.6% | +29.0% | +99.8% | +36.2% | +26.5% |  | +41.6% |
| G14.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +16.4% | +14.0% | +72.3% | +34.3% | +12.7% |  | +29.9% |
| G14.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +17.4% | +32.5% | +109.4% | +34.9% | +30.4% |  | +44.9% |
| G14.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +17.2% | +53.3% | +152.6% | +42.7% | +49.9% |  | +63.1% |
| G14.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +18.1% | +38.2% | +135.8% | +37.4% | +54.8% |  | +56.9% |
| G14.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +18.0% | +38.6% | +129.6% | +39.5% | +51.9% |  | +55.5% |
| G14.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +27.5% | +38.2% | +133.1% | +36.9% | +53.5% |  | +57.8% |
| G14.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +27.7% | +39.0% | +130.0% | +37.7% | +50.5% |  | +57.0% |
| G14.Q75.G67 | month-end | drift | storm | +30.5% | +41.5% | +141.7% | +41.9% | +53.8% |  | +61.9% |
| G14.Q75.G67 | month-end | monthly EW | storm | +30.5% | +42.0% | +130.0% | +42.9% | +48.4% |  | +58.8% |
| G14.Q75.G67 | month-end | monthly EW | storm + trend half | +28.6% | +24.2% | +99.7% | +41.1% | +34.4% |  | +45.6% |
| G14.Q75.G67 | month-end | monthly EW | storm + trend out | +26.6% | +8.4% | +72.8% | +39.2% | +21.2% |  | +33.6% |
| G14.Q75.G67 | month-end | monthly EW | trend half | +30.5% | +27.3% | +110.0% | +43.1% | +38.9% |  | +50.0% |
| G14.Q75.G67 | month-end | monthly EW | none | +34.1% | +48.8% | +153.2% | +47.1% | +58.2% |  | +68.3% |
| G14.U100.G67 | daily | drift | storm | -8.3% | +61.1% | +123.4% | +37.9% | +45.7% |  | +52.0% |
| G14.U100.G67 | daily | monthly EW | storm | -8.9% | +60.9% | +118.1% | +38.7% | +43.4% |  | +50.5% |
| G14.U100.G67 | daily, 3-day confirmation | drift | storm | +19.3% | +47.1% | +133.0% | +42.4% | +46.1% |  | +57.6% |
| G14.U100.G67 | daily, 3-day confirmation | monthly EW | storm | +19.1% | +47.2% | +127.0% | +41.2% | +43.7% |  | +55.6% |
| G14.U100.G67 | daily, 5-day confirmation | drift | storm | +12.9% | +48.0% | +127.9% | +43.8% | +53.6% |  | +57.2% |
| G14.U100.G67 | daily, 5-day confirmation | monthly EW | storm | +12.4% | +48.3% | +123.0% | +44.0% | +52.8% |  | +56.1% |
| G14.U100.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +0.4% | +45.7% | +119.9% | +45.0% | +51.6% |  | +52.5% |
| G14.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +12.3% | +30.6% | +91.7% | +41.0% | +37.3% |  | +42.6% |
| G14.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +12.1% | +14.5% | +63.9% | +37.9% | +22.8% |  | +30.3% |
| G14.U100.G67 | daily, 5-day confirmation | monthly EW | trend half | +13.1% | +34.6% | +102.7% | +37.0% | +41.6% |  | +45.8% |
| G14.U100.G67 | daily, 5-day confirmation | monthly EW | none | +12.9% | +57.2% | +148.4% | +44.4% | +62.2% |  | +65.0% |
| G14.U100.G67 | daily, 5-day confirmation, list join | drift | storm | +10.8% | +51.4% | +123.5% | +42.7% | +57.9% |  | +57.3% |
| G14.U100.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +10.1% | +50.5% | +118.9% | +43.7% | +55.7% |  | +55.8% |
| G14.U100.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +20.6% | +63.0% | +111.7% | +33.7% | +46.6% |  | +55.1% |
| G14.U100.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +19.9% | +61.1% | +107.4% | +34.2% | +45.0% |  | +53.5% |
| G14.U100.G67 | month-end | drift | storm | +21.7% | +53.0% | +125.4% | +42.0% | +54.7% |  | +59.3% |
| G14.U100.G67 | month-end | monthly EW | storm | +21.1% | +51.4% | +115.5% | +42.9% | +49.6% |  | +56.1% |
| G14.U100.G67 | month-end | monthly EW | storm + trend half | +19.4% | +32.5% | +88.4% | +40.1% | +36.4% |  | +43.4% |
| G14.U100.G67 | month-end | monthly EW | storm + trend out | +17.5% | +15.5% | +64.1% | +37.2% | +24.0% |  | +31.7% |
| G14.U100.G67 | month-end | monthly EW | trend half | +21.1% | +36.2% | +100.5% | +40.5% | +40.4% |  | +47.7% |
| G14.U100.G67 | month-end | monthly EW | none | +24.5% | +59.4% | +142.8% | +45.2% | +58.3% |  | +66.0% |
| G13.Q75.G67 | daily | drift | storm | +12.3% | +37.3% | +134.9% | +38.5% | +40.8% |  | +52.8% |
| G13.Q75.G67 | daily | monthly EW | storm | +12.2% | +38.6% | +132.6% | +40.3% | +38.3% |  | +52.4% |
| G13.Q75.G67 | daily, 3-day confirmation | drift | storm | +27.7% | +36.5% | +153.0% | +39.3% | +34.4% |  | +58.2% |
| G13.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +27.5% | +37.6% | +147.0% | +40.1% | +30.0% |  | +56.5% |
| G13.Q75.G67 | daily, 5-day confirmation | drift | storm | +26.6% | +42.7% | +148.7% | +36.4% | +39.6% |  | +58.8% |
| G13.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +26.6% | +43.9% | +139.5% | +37.8% | +37.4% |  | +57.0% |
| G13.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +13.0% | +39.0% | +136.7% | +38.0% | +35.6% |  | +52.5% |
| G13.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +24.1% | +27.5% | +107.5% | +35.7% | +22.9% |  | +43.6% |
| G13.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +21.7% | +12.7% | +79.1% | +33.6% | +9.4% |  | +31.3% |
| G13.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +25.0% | +31.0% | +117.5% | +34.4% | +26.7% |  | +46.9% |
| G13.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +27.2% | +51.6% | +162.1% | +42.4% | +45.7% |  | +65.8% |
| G13.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +26.4% | +39.4% | +143.0% | +42.1% | +52.9% |  | +60.8% |
| G13.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +26.4% | +40.2% | +135.9% | +44.2% | +49.5% |  | +59.2% |
| G13.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +24.7% | +33.5% | +142.7% | +36.6% | +45.5% |  | +56.6% |
| G13.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +24.5% | +34.4% | +140.2% | +37.3% | +41.6% |  | +55.6% |
| G13.Q75.G67 | month-end | drift | storm | +27.5% | +45.4% | +141.3% | +49.2% | +50.8% |  | +62.8% |
| G13.Q75.G67 | month-end | monthly EW | storm | +27.3% | +46.1% | +128.8% | +50.0% | +44.9% |  | +59.4% |
| G13.Q75.G67 | month-end | monthly EW | storm + trend half | +25.4% | +27.7% | +98.7% | +48.7% | +31.1% |  | +46.3% |
| G13.Q75.G67 | month-end | monthly EW | storm + trend out | +23.5% | +11.3% | +71.9% | +47.2% | +18.1% |  | +34.4% |
| G13.Q75.G67 | month-end | monthly EW | trend half | +27.3% | +30.9% | +108.8% | +50.8% | +35.5% |  | +50.7% |
| G13.Q75.G67 | month-end | monthly EW | none | +30.8% | +53.2% | +151.8% | +54.5% | +54.6% |  | +69.0% |
| G13.U100.G67 | daily | drift | storm | -6.5% | +61.3% | +122.0% | +38.9% | +50.4% |  | +53.2% |
| G13.U100.G67 | daily | monthly EW | storm | -7.2% | +61.0% | +116.5% | +39.5% | +48.3% |  | +51.6% |
| G13.U100.G67 | daily, 3-day confirmation | drift | storm | +24.8% | +50.5% | +132.0% | +43.6% | +39.4% |  | +58.1% |
| G13.U100.G67 | daily, 3-day confirmation | monthly EW | storm | +24.9% | +50.7% | +128.0% | +42.3% | +36.6% |  | +56.5% |
| G13.U100.G67 | daily, 5-day confirmation | drift | storm | +25.3% | +51.3% | +125.9% | +44.8% | +42.7% |  | +58.0% |
| G13.U100.G67 | daily, 5-day confirmation | monthly EW | storm | +25.4% | +51.7% | +122.1% | +45.0% | +41.8% |  | +57.2% |
| G13.U100.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +11.5% | +48.2% | +120.1% | +45.8% | +41.7% |  | +53.5% |
| G13.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +23.0% | +33.6% | +91.2% | +41.8% | +27.2% |  | +43.3% |
| G13.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +20.5% | +17.2% | +63.7% | +38.6% | +13.6% |  | +30.7% |
| G13.U100.G67 | daily, 5-day confirmation | monthly EW | trend half | +23.8% | +37.7% | +101.5% | +37.8% | +31.2% |  | +46.4% |
| G13.U100.G67 | daily, 5-day confirmation | monthly EW | none | +26.0% | +60.8% | +145.9% | +45.3% | +50.6% |  | +65.7% |
| G13.U100.G67 | daily, 5-day confirmation, list join | drift | storm | +22.8% | +53.0% | +123.9% | +44.0% | +51.2% |  | +59.0% |
| G13.U100.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +22.6% | +52.0% | +119.5% | +45.0% | +49.0% |  | +57.6% |
| G13.U100.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +20.6% | +63.3% | +111.1% | +34.0% | +45.7% |  | +54.9% |
| G13.U100.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +19.9% | +61.7% | +106.5% | +34.4% | +44.0% |  | +53.3% |
| G13.U100.G67 | month-end | drift | storm | +23.3% | +54.1% | +128.8% | +45.0% | +48.3% |  | +59.9% |
| G13.U100.G67 | month-end | monthly EW | storm | +22.8% | +52.3% | +118.5% | +45.9% | +43.1% |  | +56.5% |
| G13.U100.G67 | month-end | monthly EW | storm + trend half | +21.0% | +33.3% | +91.3% | +42.9% | +30.2% |  | +43.7% |
| G13.U100.G67 | month-end | monthly EW | storm + trend out | +19.2% | +16.3% | +66.8% | +39.8% | +17.9% |  | +32.0% |
| G13.U100.G67 | month-end | monthly EW | trend half | +22.8% | +37.0% | +102.6% | +43.3% | +34.4% |  | +48.0% |
| G13.U100.G67 | month-end | monthly EW | none | +26.2% | +60.4% | +144.2% | +48.2% | +52.4% |  | +66.3% |
| G12.Q75.G67 | daily | drift | storm | +13.7% | +37.9% | +147.0% | +47.7% | +36.0% |  | +56.4% |
| G12.Q75.G67 | daily | monthly EW | storm | +13.7% | +39.2% | +144.9% | +49.0% | +36.0% |  | +56.6% |
| G12.Q75.G67 | daily, 3-day confirmation | drift | storm | +31.1% | +34.9% | +160.3% | +46.6% | +30.2% |  | +60.6% |
| G12.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +31.0% | +36.2% | +155.8% | +47.3% | +28.2% |  | +59.7% |
| G12.Q75.G67 | daily, 5-day confirmation | drift | storm | +28.3% | +40.5% | +153.9% | +42.2% | +37.8% |  | +60.5% |
| G12.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +28.3% | +42.2% | +148.4% | +43.5% | +37.1% |  | +59.9% |
| G12.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +14.0% | +37.2% | +145.6% | +41.0% | +35.4% |  | +54.6% |
| G12.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +25.8% | +25.9% | +113.9% | +42.6% | +22.5% |  | +46.1% |
| G12.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +23.3% | +11.2% | +83.5% | +41.7% | +8.8% |  | +33.7% |
| G12.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +26.7% | +29.4% | +124.3% | +38.3% | +26.1% |  | +49.0% |
| G12.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +28.8% | +49.8% | +172.2% | +44.4% | +45.1% |  | +68.1% |
| G12.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +28.0% | +38.7% | +155.3% | +49.7% | +52.0% |  | +64.7% |
| G12.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +28.0% | +39.5% | +147.4% | +51.8% | +49.7% |  | +63.3% |
| G12.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +26.3% | +38.9% | +148.2% | +43.6% | +38.4% |  | +59.1% |
| G12.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +26.2% | +40.3% | +145.7% | +44.1% | +37.5% |  | +58.7% |
| G12.Q75.G67 | month-end | drift | storm | +27.7% | +47.7% | +152.2% | +51.4% | +47.1% |  | +65.2% |
| G12.Q75.G67 | month-end | monthly EW | storm | +27.4% | +48.6% | +137.6% | +51.5% | +42.4% |  | +61.5% |
| G12.Q75.G67 | month-end | monthly EW | storm + trend half | +25.5% | +29.9% | +104.3% | +50.5% | +28.4% |  | +47.7% |
| G12.Q75.G67 | month-end | monthly EW | storm + trend out | +23.6% | +13.2% | +74.9% | +49.3% | +15.3% |  | +35.3% |
| G12.Q75.G67 | month-end | monthly EW | trend half | +27.4% | +33.1% | +115.7% | +50.8% | +32.6% |  | +51.9% |
| G12.Q75.G67 | month-end | monthly EW | none | +31.0% | +55.8% | +163.7% | +53.1% | +51.6% |  | +71.0% |
| G12.U100.G67 | daily | drift | storm | +8.3% | +65.6% | +129.3% | +44.9% | +39.2% |  | +57.5% |
| G12.U100.G67 | daily | monthly EW | storm | +7.7% | +65.6% | +123.8% | +44.6% | +39.3% |  | +56.2% |
| G12.U100.G67 | daily, 3-day confirmation | drift | storm | +27.6% | +53.5% | +142.3% | +45.9% | +35.5% |  | +61.0% |
| G12.U100.G67 | daily, 3-day confirmation | monthly EW | storm | +27.3% | +53.5% | +138.2% | +44.3% | +34.6% |  | +59.6% |
| G12.U100.G67 | daily, 5-day confirmation | drift | storm | +25.3% | +52.5% | +137.2% | +46.0% | +37.6% |  | +59.7% |
| G12.U100.G67 | daily, 5-day confirmation | monthly EW | storm | +25.4% | +52.9% | +133.6% | +46.2% | +38.0% |  | +59.2% |
| G12.U100.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +11.5% | +49.4% | +130.5% | +44.8% | +37.9% |  | +54.8% |
| G12.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +23.0% | +34.6% | +101.2% | +42.8% | +23.8% |  | +45.1% |
| G12.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +20.5% | +18.1% | +72.3% | +39.4% | +10.5% |  | +32.2% |
| G12.U100.G67 | daily, 5-day confirmation | monthly EW | trend half | +23.8% | +38.8% | +112.0% | +35.4% | +27.7% |  | +47.6% |
| G12.U100.G67 | daily, 5-day confirmation | monthly EW | none | +26.0% | +62.0% | +158.6% | +42.0% | +46.6% |  | +67.0% |
| G12.U100.G67 | daily, 5-day confirmation, list join | drift | storm | +25.0% | +54.3% | +125.5% | +49.4% | +46.6% |  | +60.2% |
| G12.U100.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +25.1% | +53.5% | +120.7% | +49.8% | +45.7% |  | +59.0% |
| G12.U100.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +23.1% | +64.5% | +130.1% | +34.7% | +36.3% |  | +57.7% |
| G12.U100.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +22.6% | +63.0% | +125.8% | +34.8% | +36.4% |  | +56.5% |
| G12.U100.G67 | month-end | drift | storm | +24.0% | +53.9% | +128.4% | +50.0% | +43.5% |  | +59.9% |
| G12.U100.G67 | month-end | monthly EW | storm | +23.7% | +52.0% | +117.6% | +50.2% | +39.8% |  | +56.7% |
| G12.U100.G67 | month-end | monthly EW | storm + trend half | +21.9% | +33.1% | +90.5% | +47.5% | +26.8% |  | +44.0% |
| G12.U100.G67 | month-end | monthly EW | storm + trend out | +20.1% | +16.0% | +66.1% | +44.7% | +14.7% |  | +32.3% |
| G12.U100.G67 | month-end | monthly EW | trend half | +23.7% | +36.7% | +101.5% | +45.9% | +30.9% |  | +47.8% |
| G12.U100.G67 | month-end | monthly EW | none | +27.2% | +60.1% | +142.4% | +49.4% | +48.8% |  | +65.6% |
| G11.Q75.G67 | daily | drift | storm | +13.3% | +41.5% | +150.6% | +46.4% | +39.3% |  | +58.2% |
| G11.Q75.G67 | daily | monthly EW | storm | +13.3% | +43.1% | +148.1% | +47.9% | +39.1% |  | +58.3% |
| G11.Q75.G67 | daily, 3-day confirmation | drift | storm | +31.1% | +38.3% | +165.3% | +47.5% | +33.5% |  | +63.1% |
| G11.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +31.0% | +40.0% | +160.6% | +48.4% | +31.7% |  | +62.3% |
| G11.Q75.G67 | daily, 5-day confirmation | drift | storm | +28.3% | +39.1% | +153.6% | +42.2% | +38.7% |  | +60.4% |
| G11.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +28.3% | +40.5% | +148.0% | +43.5% | +38.1% |  | +59.7% |
| G11.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +14.0% | +35.6% | +144.7% | +41.0% | +36.5% |  | +54.4% |
| G11.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +25.8% | +23.7% | +113.6% | +42.6% | +23.4% |  | +45.8% |
| G11.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +23.3% | +8.7% | +83.2% | +41.7% | +9.6% |  | +33.3% |
| G11.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +26.7% | +27.1% | +124.0% | +38.3% | +27.1% |  | +48.6% |
| G11.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +28.8% | +48.0% | +171.8% | +44.4% | +46.2% |  | +67.8% |
| G11.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +28.3% | +38.4% | +155.2% | +47.4% | +53.7% |  | +64.6% |
| G11.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +28.3% | +39.1% | +146.5% | +49.7% | +50.9% |  | +62.9% |
| G11.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +26.3% | +41.0% | +152.5% | +45.5% | +38.3% |  | +60.7% |
| G11.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +26.2% | +42.6% | +149.6% | +46.1% | +37.4% |  | +60.4% |
| G11.Q75.G67 | month-end | drift | storm | +41.9% | +45.8% | +152.3% | +49.3% | +48.8% |  | +67.6% |
| G11.Q75.G67 | month-end | monthly EW | storm | +41.6% | +45.8% | +136.9% | +49.7% | +43.4% |  | +63.5% |
| G11.Q75.G67 | month-end | monthly EW | storm + trend half | +38.9% | +27.2% | +103.7% | +48.5% | +28.8% |  | +49.4% |
| G11.Q75.G67 | month-end | monthly EW | storm + trend out | +36.2% | +10.7% | +74.4% | +47.2% | +15.1% |  | +36.7% |
| G11.Q75.G67 | month-end | monthly EW | trend half | +38.9% | +30.4% | +113.4% | +48.7% | +33.0% |  | +52.9% |
| G11.Q75.G67 | month-end | monthly EW | none | +41.6% | +52.8% | +159.2% | +50.0% | +52.6% |  | +71.2% |
| G11.U100.G67 | daily | drift | storm | +10.5% | +67.8% | +145.3% | +48.3% | +37.4% |  | +61.9% |
| G11.U100.G67 | daily | monthly EW | storm | +10.0% | +67.8% | +140.1% | +48.2% | +38.0% |  | +60.8% |
| G11.U100.G67 | daily, 3-day confirmation | drift | storm | +32.9% | +56.2% | +153.6% | +45.8% | +36.4% |  | +65.0% |
| G11.U100.G67 | daily, 3-day confirmation | monthly EW | storm | +32.7% | +56.7% | +149.9% | +44.0% | +35.3% |  | +63.7% |
| G11.U100.G67 | daily, 5-day confirmation | drift | storm | +27.1% | +56.3% | +148.2% | +46.7% | +37.3% |  | +63.1% |
| G11.U100.G67 | daily, 5-day confirmation | monthly EW | storm | +27.2% | +56.9% | +144.7% | +45.9% | +37.5% |  | +62.4% |
| G11.U100.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +12.5% | +53.3% | +141.8% | +43.3% | +37.2% |  | +57.6% |
| G11.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +24.7% | +37.4% | +109.8% | +44.1% | +23.7% |  | +47.9% |
| G11.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +22.2% | +19.8% | +79.0% | +42.2% | +10.6% |  | +34.8% |
| G11.U100.G67 | daily, 5-day confirmation | monthly EW | trend half | +25.6% | +41.9% | +121.2% | +36.7% | +27.4% |  | +50.6% |
| G11.U100.G67 | daily, 5-day confirmation | monthly EW | none | +27.7% | +66.9% | +170.9% | +41.9% | +45.6% |  | +70.6% |
| G11.U100.G67 | daily, 5-day confirmation, list join | drift | storm | +27.1% | +61.3% | +136.9% | +51.2% | +48.1% |  | +64.9% |
| G11.U100.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +27.2% | +60.8% | +131.5% | +51.9% | +46.3% |  | +63.5% |
| G11.U100.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +24.7% | +64.8% | +140.9% | +38.0% | +34.4% |  | +60.6% |
| G11.U100.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +24.3% | +64.1% | +136.2% | +38.6% | +34.3% |  | +59.5% |
| G11.U100.G67 | month-end | drift | storm | +26.3% | +61.1% | +135.9% | +52.8% | +44.4% |  | +64.1% |
| G11.U100.G67 | month-end | monthly EW | storm | +26.0% | +59.8% | +123.2% | +53.0% | +39.5% |  | +60.3% |
| G11.U100.G67 | month-end | monthly EW | storm + trend half | +24.2% | +39.7% | +94.5% | +50.3% | +25.5% |  | +46.8% |
| G11.U100.G67 | month-end | monthly EW | storm + trend out | +22.3% | +21.6% | +68.7% | +47.5% | +12.4% |  | +34.5% |
| G11.U100.G67 | month-end | monthly EW | trend half | +26.0% | +43.6% | +106.0% | +48.0% | +29.5% |  | +50.6% |
| G11.U100.G67 | month-end | monthly EW | none | +29.6% | +68.3% | +149.4% | +50.3% | +48.2% |  | +69.2% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -4.4% | -24.3% | -23.4% | -20.7% | -26.6% | -26.6% |
| G15.Q75.G67 | storm [executed one close later] | -7.2% | -25.2% | -21.9% | -21.9% | -28.4% | -26.0% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -4.4% | -24.6% | -22.3% | -19.9% | -26.0% | -24.6% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -4.4% | -23.9% | -22.3% | -19.1% | -25.1% | -24.6% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -4.4% | -23.0% | -22.8% | -22.7% | -17.9% | -24.2% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -4.4% | -23.7% | -23.4% | -23.8% | -20.6% | -25.7% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -4.4% | -26.1% | -23.4% | -21.5% | -25.3% | -31.7% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -4.4% | -27.2% | -23.4% | -20.7% | -25.1% | -28.3% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -4.4% | -25.6% | -23.6% | -20.7% | -25.5% | -28.3% |
| G15.Q75.G67 | storm + trend half | -2.2% | -26.2% | -19.0% | -20.7% | -24.2% | -24.2% |
| G15.Q75.G67 | storm + trend out | 0.0% | -28.8% | -14.5% | -20.7% | -22.0% | -23.4% |
| G15.Q75.G67 | trend half | -28.1% | -27.8% | -25.4% | -26.5% | -24.8% | -24.2% |
| G15.Q75.G67 | none | -49.6% | -27.6% | -35.6% | -32.9% | -27.6% | -26.6% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -4.4% | -19.8% | -15.1% | -19.6% | -20.8% | -19.8% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -4.4% | -20.3% | -17.2% | -20.7% | -23.1% | -24.9% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -14.1% | -19.8% | -15.1% | -24.0% | -20.8% | -19.8% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -4.4% | -22.8% | -21.4% | -18.0% | -21.4% | -19.8% |
| G15.Q75.G67 | storm, V-shape 2x all | -4.4% | -24.3% | -23.4% | -20.7% | -26.6% | -26.6% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -4.4% | -24.3% | -23.4% | -20.7% | -26.6% | -26.6% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -4.4% | -24.3% | -23.4% | -20.7% | -26.6% | -26.6% |
| G15.Q75.G67 | storm + V 1x all | -4.4% | -24.3% | -22.9% | -20.7% | -26.6% | -26.6% |
| G15.Q75.G67 | storm + V 2x top-quartile | -4.4% | -24.3% | -22.9% | -20.7% | -26.6% | -26.6% |
| G15.Q75.G67 | storm + V 2x all | -4.4% | -24.3% | -22.9% | -20.7% | -26.6% | -26.6% |
| G15.Q75.G67 | storm + V 3x top-quartile | -4.4% | -24.3% | -22.9% | -20.7% | -26.6% | -26.6% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -4.4% | -24.3% | -22.9% | -20.7% | -26.6% | -26.6% |
| G15.Q75.G67 | storm + V stop-sized all | -4.4% | -24.3% | -22.9% | -20.7% | -26.6% | -26.6% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -4.4% | -24.3% | -23.4% | -20.7% | -26.6% | -26.6% |
| G15.Q75.G67 | storm + V 2x all, index exit | -4.4% | -24.3% | -23.4% | -20.7% | -26.6% | -26.6% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -4.4% | -24.3% | -23.4% | -20.7% | -26.6% | -26.6% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -4.4% | -24.3% | -23.4% | -20.7% | -26.6% | -26.6% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -4.4% | -24.3% | -23.4% | -20.7% | -26.6% | -26.6% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -4.4% | -24.3% | -23.4% | -20.7% | -26.6% | -26.6% |
| G15.Q75.G67 | storm, 2x in V windows | -4.4% | -24.3% | -23.4% | -20.7% | -26.6% | -26.6% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -4.4% | -24.3% | -23.4% | -20.7% | -26.6% | -26.6% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -4.4% | -24.3% | -23.4% | -20.7% | -26.6% | -26.6% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -4.4% | -24.3% | -23.4% | -20.7% | -26.6% | -26.6% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -4.4% | -24.3% | -23.4% | -20.7% | -26.6% | -26.6% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -4.4% | -24.3% | -23.4% | -20.7% | -26.6% | -26.6% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -4.4% | -24.3% | -23.4% | -20.7% | -26.6% | -26.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -4.4% | -24.3% | -23.4% | -20.7% | -26.6% | -26.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -4.4% | -24.3% | -23.4% | -20.7% | -26.6% | -26.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -4.4% | -24.3% | -23.4% | -20.7% | -26.6% | -26.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -4.4% | -24.3% | -23.4% | -20.7% | -26.6% | -26.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -4.4% | -24.3% | -23.4% | -20.7% | -26.6% | -26.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | -4.4% | -24.3% | -23.4% | -20.7% | -26.6% | -26.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | -4.4% | -24.3% | -23.4% | -20.7% | -26.6% | -26.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | -4.4% | -24.3% | -23.4% | -20.7% | -26.6% | -26.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | -4.4% | -24.3% | -23.4% | -20.7% | -26.6% | -26.6% |
| G15.U100.G67 | storm | -4.4% | -24.5% | -22.3% | -21.6% | -24.5% | -22.3% |
| G15.U100.G67 | storm [executed one close later] | -7.2% | -25.2% | -20.8% | -21.9% | -26.8% | -21.7% |
| G15.U100.G67 | storm + trend half | -2.2% | -26.4% | -19.0% | -21.6% | -22.4% | -20.6% |
| G15.U100.G67 | storm + trend out | 0.0% | -29.0% | -15.8% | -21.6% | -20.4% | -19.6% |
| G15.U100.G67 | trend half | -26.4% | -28.1% | -23.2% | -27.8% | -23.0% | -20.6% |
| G15.U100.G67 | none | -47.1% | -28.0% | -30.6% | -31.9% | -25.7% | -22.3% |
| G14.Q75.G67 | storm | -4.4% | -24.3% | -22.9% | -20.9% | -25.8% | -27.1% |
| G14.Q75.G67 | storm [executed one close later] | -7.2% | -25.3% | -21.4% | -22.5% | -27.7% | -26.4% |
| G14.Q75.G67 | storm + trend half | -2.2% | -26.2% | -18.4% | -20.9% | -23.4% | -24.6% |
| G14.Q75.G67 | storm + trend out | 0.0% | -28.7% | -14.0% | -20.9% | -21.2% | -23.0% |
| G14.Q75.G67 | trend half | -28.1% | -27.8% | -24.9% | -26.4% | -24.0% | -24.6% |
| G14.Q75.G67 | none | -49.6% | -27.6% | -35.1% | -33.2% | -26.8% | -27.1% |
| G14.U100.G67 | storm | -4.4% | -23.2% | -22.2% | -22.0% | -25.2% | -22.5% |
| G14.U100.G67 | storm [executed one close later] | -7.2% | -24.1% | -20.8% | -22.4% | -27.4% | -21.9% |
| G14.U100.G67 | storm + trend half | -2.2% | -25.9% | -18.7% | -22.0% | -22.7% | -20.7% |
| G14.U100.G67 | storm + trend out | 0.0% | -29.4% | -15.3% | -22.0% | -20.2% | -19.6% |
| G14.U100.G67 | trend half | -26.4% | -27.7% | -22.4% | -28.2% | -23.3% | -20.7% |
| G14.U100.G67 | none | -47.1% | -26.9% | -29.5% | -32.2% | -26.4% | -22.5% |
| G13.Q75.G67 | storm | -4.4% | -25.0% | -22.9% | -22.6% | -26.3% | -27.3% |
| G13.Q75.G67 | storm [executed one close later] | -7.2% | -26.0% | -21.4% | -23.4% | -28.0% | -26.6% |
| G13.Q75.G67 | storm + trend half | -2.2% | -27.0% | -18.4% | -22.6% | -23.8% | -24.6% |
| G13.Q75.G67 | storm + trend out | 0.0% | -29.5% | -14.0% | -22.6% | -21.4% | -23.5% |
| G13.Q75.G67 | trend half | -28.1% | -28.6% | -24.9% | -29.6% | -24.3% | -24.6% |
| G13.Q75.G67 | none | -49.6% | -28.3% | -35.1% | -35.4% | -27.3% | -27.3% |
| G13.U100.G67 | storm | -4.4% | -23.2% | -22.7% | -23.0% | -25.9% | -22.8% |
| G13.U100.G67 | storm [executed one close later] | -7.2% | -24.2% | -21.3% | -23.3% | -27.8% | -22.3% |
| G13.U100.G67 | storm + trend half | -2.2% | -26.0% | -19.0% | -23.0% | -23.3% | -20.8% |
| G13.U100.G67 | storm + trend out | 0.0% | -29.4% | -15.4% | -23.0% | -20.7% | -19.5% |
| G13.U100.G67 | trend half | -24.1% | -27.7% | -23.1% | -29.3% | -23.9% | -20.8% |
| G13.U100.G67 | none | -43.7% | -26.9% | -30.7% | -34.6% | -27.1% | -22.8% |
| G12.Q75.G67 | storm | -4.4% | -25.9% | -22.6% | -23.4% | -26.5% | -27.8% |
| G12.Q75.G67 | storm [executed one close later] | -7.2% | -27.4% | -21.0% | -24.6% | -28.1% | -27.1% |
| G12.Q75.G67 | storm + trend half | -2.2% | -28.2% | -18.1% | -23.4% | -23.8% | -25.1% |
| G12.Q75.G67 | storm + trend out | 0.0% | -31.3% | -13.5% | -23.4% | -21.3% | -23.1% |
| G12.Q75.G67 | trend half | -25.8% | -29.3% | -25.6% | -29.0% | -24.1% | -25.1% |
| G12.Q75.G67 | none | -46.3% | -28.0% | -36.8% | -32.8% | -27.0% | -27.8% |
| G12.U100.G67 | storm | -4.4% | -23.2% | -21.8% | -22.7% | -26.0% | -22.8% |
| G12.U100.G67 | storm [executed one close later] | -7.2% | -24.2% | -20.2% | -23.3% | -27.9% | -22.3% |
| G12.U100.G67 | storm + trend half | -2.2% | -26.0% | -18.1% | -22.7% | -23.3% | -20.8% |
| G12.U100.G67 | storm + trend out | 0.0% | -29.4% | -14.5% | -22.7% | -20.8% | -19.5% |
| G12.U100.G67 | trend half | -24.1% | -27.7% | -22.1% | -27.7% | -23.9% | -20.8% |
| G12.U100.G67 | none | -43.7% | -26.9% | -29.7% | -30.4% | -27.1% | -22.8% |
| G11.Q75.G67 | storm | -4.4% | -24.9% | -22.8% | -23.9% | -26.8% | -25.4% |
| G11.Q75.G67 | storm [executed one close later] | -7.2% | -26.4% | -21.0% | -25.3% | -28.2% | -24.4% |
| G11.Q75.G67 | storm + trend half | -2.2% | -27.3% | -18.4% | -23.9% | -24.1% | -22.6% |
| G11.Q75.G67 | storm + trend out | 0.0% | -30.4% | -14.0% | -23.9% | -21.6% | -22.1% |
| G11.Q75.G67 | trend half | -25.8% | -28.3% | -25.7% | -28.6% | -24.4% | -22.6% |
| G11.Q75.G67 | none | -46.3% | -27.0% | -36.5% | -31.6% | -27.3% | -25.4% |
| G11.U100.G67 | storm | -4.4% | -24.0% | -21.4% | -23.8% | -25.3% | -20.8% |
| G11.U100.G67 | storm [executed one close later] | -7.2% | -25.3% | -19.8% | -24.8% | -27.1% | -20.0% |
| G11.U100.G67 | storm + trend half | -2.2% | -27.2% | -17.7% | -23.8% | -22.7% | -18.6% |
| G11.U100.G67 | storm + trend out | 0.0% | -31.1% | -14.1% | -23.8% | -20.3% | -17.6% |
| G11.U100.G67 | trend half | -24.1% | -28.4% | -21.9% | -32.9% | -23.3% | -18.6% |
| G11.U100.G67 | none | -43.7% | -26.7% | -29.7% | -39.8% | -26.3% | -20.8% |
| exposure: storm (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.11 | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.52 | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.13 | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.16 | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -48.8% | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +45.0% | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.9% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 49; median capture 31%, median share of time held 38%, median round trips 6, median re-buy price vs the previous exit +27.0% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 5 | 15% | +25288% | +7% | 1% | -48% | -16% | +67% | +370% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 17 | 39% | +7747% | +18% | 4% | -69% | -28% | +37% | +26% |
| NFLX | 2009-10-28 → 2021-04-27 | 11.5 | 6 | 41% | +6510% | +782% | 52% | -82% | -19% | +283% | +44% |
| 6857.T | 2012-06-29 → 2026-11-18 | 14.4 | 3 | 8% | +5241% | +38% | 8% | -59% | -16% | +82% | +1691% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 9 | 45% | +5097% | +692% | 52% | -85% | -23% | +191% | +21% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 4 | 25% | +3634% | +26% | 6% | -66% | -15% | +25% | +239% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 10 | 32% | +3268% | +115% | 22% | -64% | -17% | +97% | +19% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 4 | 34% | +2985% | +233% | 35% | -46% | -9% | +240% | +127% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 10 | 35% | +2783% | +91% | 19% | -59% | -18% | +45% | +17% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 11 | 26% | +2740% | -36% | -13% | -54% | -18% | +42% | +18% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 9 | 28% | +2436% | +144% | 28% | -66% | -22% | +67% | +21% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 2 | 15% | +2059% | -11% | -4% | -73% | -34% | +34% | +2335% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 46% | +1826% | +65% | 17% | -51% | -19% | +83% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| PERSISTENT.NS | 2013-02-25 → 2024-04-26 | 11.2 | 3 | 19% | +1695% | +49% | 14% | -56% | -8% | +46% | +287% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 57% | +1578% | +245% | 44% | -51% | -14% | +104% | +17% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 3 | 37% | +1471% | +318% | 52% | -61% | +5% | +177% | +171% |
| NOVO-B.CO | 2010-12-30 → 2024-09-24 | 13.7 | 2 | 10% | +1367% | +14% | 5% | -46% | -4% | +18% | +1188% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 50% | +1331% | +50% | 15% | -48% | -14% | +46% | +50% |
| ULTA | 2010-08-20 → 2019-08-20 | 9.0 | 10 | 63% | +1299% | +228% | 45% | -39% | -23% | +174% | +19% |
| DXCM | 2013-11-13 → 2023-08-14 | 9.7 | 7 | 37% | +1275% | +267% | 50% | -58% | -16% | +88% | +17% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 2 | 9% | +1218% | +13% | 5% | -58% | -9% | +23% | +1071% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 48% | +1178% | +180% | 40% | -48% | -23% | +105% | +27% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 19% | +1130% | +16% | 6% | -56% | -4% | +14% | +237% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 53; median capture 41%, median share of time held 45%, median round trips 7, median re-buy price vs the previous exit +23.9% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 7 | 20% | +25288% | +9% | 2% | -48% | -17% | +67% | +32% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 20 | 45% | +7747% | +17% | 4% | -69% | -28% | +37% | +18% |
| NFLX | 2009-10-28 → 2022-01-05 | 12.2 | 7 | 41% | +7320% | +685% | 48% | -82% | -19% | +283% | +35% |
| 6857.T | 2012-06-29 → 2026-11-18 | 14.4 | 3 | 8% | +5241% | +38% | 8% | -59% | -16% | +82% | +1691% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 9 | 45% | +5097% | +692% | 52% | -85% | -23% | +191% | +21% |
| PANW | 2014-02-07 → 2026-12-31 | 12.9 | 13 | 47% | +4546% | +186% | 27% | -48% | -23% | +105% | +24% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| BKNG | 2008-05-30 → 2025-10-02 | 17.3 | 15 | 41% | +3990% | +159% | 26% | -66% | -22% | +67% | +19% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 4 | 25% | +3634% | +26% | 6% | -66% | -15% | +25% | +239% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 12 | 40% | +3268% | +128% | 23% | -64% | -17% | +97% | +17% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 5 | 57% | +2985% | +723% | 61% | -46% | -9% | +240% | +24% |
| TDG | 2008-01-03 → 2021-08-18 | 13.6 | 8 | 67% | +2931% | +861% | 66% | -63% | -10% | +255% | +12% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 10 | 36% | +2783% | +135% | 25% | -59% | -18% | +45% | +15% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 14 | 36% | +2740% | -24% | -8% | -54% | -18% | +42% | +20% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 2 | 15% | +2059% | -11% | -4% | -73% | -34% | +34% | +2335% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 46% | +1826% | +65% | 17% | -51% | -19% | +83% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| HEI | 2013-01-30 → 2026-12-31 | 13.9 | 10 | 46% | +1739% | +253% | 43% | -58% | -14% | +147% | +15% |
| PERSISTENT.NS | 2013-02-25 → 2024-04-26 | 11.2 | 3 | 19% | +1695% | +49% | 14% | -56% | -8% | +46% | +287% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +232% | 43% | -51% | -14% | +104% | +12% |
| ASML.AS | 2012-02-14 → 2024-07-30 | 12.5 | 7 | 35% | +1577% | +128% | 29% | -56% | -4% | +116% | +26% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 3 | 37% | +1471% | +318% | 52% | -61% | +5% | +177% | +171% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| NOVO-B.CO | 2010-12-30 → 2024-09-24 | 13.7 | 3 | 18% | +1367% | +37% | 12% | -46% | -4% | +21% | +353% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 35% | +1303% | +234% | 46% | -58% | -16% | +88% | +12% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 62; median capture 40%, median share of time held 52%, median round trips 4, median re-buy price vs the previous exit +64.8% (100% of re-entries above the exit price), median worst stock drawdown in the span -53% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-12-31 | 16.4 | 3 | 27% | +26942% | +264% | 23% | -48% | -3% | +129% | +764% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 5 | 70% | +9097% | +1525% | 62% | -64% | -9% | +314% | +45% |
| TDG | 2008-01-03 → 2025-11-28 | 17.9 | 6 | 51% | +8125% | +674% | 46% | -63% | -18% | +319% | +22% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 13 | 70% | +7747% | +619% | 45% | -69% | -16% | +311% | +19% |
| NFLX | 2009-10-28 → 2021-04-27 | 11.5 | 4 | 70% | +6510% | +501% | 43% | -82% | -17% | +424% | +69% |
| 6857.T | 2012-06-29 → 2026-12-31 | 14.5 | 3 | 18% | +5138% | +138% | 22% | -59% | -16% | +81% | +370% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 4 | 73% | +5097% | +1091% | 63% | -85% | -19% | +234% | +18% |
| AXON | 2013-08-20 → 2026-07-31 | 12.9 | 8 | 61% | +4755% | +250% | 32% | -60% | -38% | +72% | +34% |
| REGN | 2009-07-29 → 2024-10-09 | 15.2 | 9 | 43% | +4630% | +167% | 25% | -54% | -18% | +354% | +30% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 63% | +4069% | +1421% | 73% | -52% | -27% | +574% | +72% |
| NVDA | 2017-05-16 → 2026-12-31 | 9.6 | 3 | 66% | +3894% | +172% | 27% | -66% | -23% | +210% | +284% |
| BKNG | 2008-05-30 → 2025-11-28 | 17.5 | 6 | 42% | +3606% | +713% | 58% | -66% | -22% | +919% | +21% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 5 | 60% | +3268% | +628% | 56% | -64% | -17% | +365% | +22% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 3 | 12% | +2893% | +14% | 4% | -54% | -7% | +22% | +539% |
| PERSISTENT.NS | 2013-02-25 → 2026-02-12 | 13.0 | 3 | 30% | +2576% | +122% | 24% | -56% | -8% | +118% | +287% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 2 | 58% | +1997% | +550% | 62% | -53% | -9% | +616% | +223% |
| SMCI | 2012-01-19 → 2025-11-28 | 13.9 | 5 | 27% | +1921% | +322% | 48% | -85% | -43% | +159% | +35% |
| ODFL | 2012-10-19 → 2023-12-12 | 11.1 | 2 | 29% | +1840% | +134% | 29% | -38% | -3% | +141% | +729% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 10 | 67% | +1668% | +478% | 61% | -70% | -9% | +175% | +16% |
| META | 2013-08-15 → 2026-04-30 | 12.7 | 8 | 61% | +1587% | +210% | 40% | -77% | -15% | +134% | +25% |
| FTNT | 2010-11-23 → 2023-11-30 | 13.0 | 10 | 65% | +1572% | +357% | 54% | -51% | -14% | +77% | +10% |
| FTAI | 2019-11-05 → 2026-11-30 | 7.1 | 2 | 32% | +1523% | -28% | -12% | -73% | -34% | +9% | +2151% |
| NOW | 2014-01-14 → 2025-09-30 | 11.7 | 7 | 68% | +1497% | +674% | 74% | -51% | -14% | +602% | +14% |
| CPRT | 2009-08-18 → 2022-01-11 | 12.4 | 2 | 40% | +1472% | +301% | 50% | -44% | -8% | +334% | +292% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 5 | 53% | +1471% | +156% | 34% | -61% | -35% | +177% | +65% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 8 | 65% | +1443% | +177% | 37% | -48% | -23% | +142% | +27% |
| NVMI.TA | 2017-09-13 → 2026-09-30 | 9.0 | 3 | 61% | +1419% | +35% | 11% | -52% | -10% | +38% | +236% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| ULTA | 2010-08-20 → 2019-08-20 | 9.0 | 5 | 78% | +1299% | +490% | 67% | -39% | -6% | +318% | +22% |
| DXCM | 2013-11-13 → 2023-08-14 | 9.7 | 5 | 73% | +1275% | +609% | 75% | -58% | -16% | +173% | +26% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 54; median capture 39%, median share of time held 51%, median round trips 4, median re-buy price vs the previous exit +31.2% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-12-31 | 16.4 | 3 | 24% | +26942% | +143% | 16% | -48% | -3% | +63% | +994% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 5 | 70% | +9097% | +1525% | 62% | -64% | -9% | +314% | +45% |
| TDG | 2008-01-03 → 2025-11-28 | 17.9 | 5 | 43% | +8125% | +688% | 47% | -63% | -10% | +319% | +14% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 13 | 70% | +7747% | +619% | 45% | -69% | -16% | +311% | +19% |
| NFLX | 2009-10-28 → 2021-04-27 | 11.5 | 4 | 70% | +6510% | +501% | 43% | -82% | -17% | +424% | +69% |
| 6857.T | 2012-06-29 → 2026-12-31 | 14.5 | 2 | 10% | +5138% | +51% | 10% | -59% | -16% | +81% | +3371% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 5 | 68% | +5097% | +806% | 56% | -85% | -19% | +191% | +25% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 62% | +4069% | +1200% | 69% | -52% | -27% | +406% | +25% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 5 | 60% | +3268% | +628% | 56% | -64% | -17% | +365% | +22% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 3 | 12% | +2893% | +14% | 4% | -54% | -7% | +22% | +539% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 8 | 38% | +2740% | +34% | 9% | -54% | -18% | +155% | +20% |
| NVDA | 2017-12-27 → 2026-12-31 | 9.0 | 3 | 50% | +2664% | -47% | -19% | -66% | -41% | +14% | +656% |
| PERSISTENT.NS | 2013-02-25 → 2026-02-12 | 13.0 | 3 | 30% | +2576% | +122% | 24% | -56% | -8% | +118% | +287% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 5 | 39% | +2436% | +574% | 59% | -66% | -22% | +919% | +17% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 2 | 58% | +1997% | +550% | 62% | -53% | -9% | +616% | +223% |
| AXON | 2015-01-05 → 2026-07-31 | 11.6 | 8 | 56% | +1954% | +48% | 13% | -60% | -38% | +67% | +34% |
| SMCI | 2012-01-19 → 2025-11-28 | 13.9 | 5 | 27% | +1921% | +322% | 48% | -85% | -43% | +159% | +35% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 12 | 60% | +1668% | +404% | 56% | -70% | -9% | +142% | +15% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| FTNT | 2010-11-23 → 2023-11-30 | 13.0 | 10 | 62% | +1572% | +353% | 54% | -51% | -14% | +77% | +10% |
| FTAI | 2019-11-05 → 2026-11-30 | 7.1 | 2 | 32% | +1523% | -28% | -12% | -73% | -34% | +9% | +2151% |
| NOW | 2014-01-14 → 2025-09-30 | 11.7 | 7 | 68% | +1497% | +674% | 74% | -51% | -14% | +602% | +14% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 5 | 53% | +1471% | +156% | 34% | -61% | -35% | +177% | +65% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 9 | 43% | +1443% | +136% | 31% | -48% | -23% | +105% | +28% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| ULTA | 2010-08-20 → 2019-08-20 | 9.0 | 5 | 78% | +1299% | +490% | 67% | -39% | -6% | +318% | +22% |
| DXCM | 2013-11-13 → 2023-08-14 | 9.7 | 5 | 73% | +1275% | +609% | 75% | -58% | -16% | +173% | +26% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 4 | 23% | +1250% | -9% | -4% | -58% | -26% | +23% | +96% |
| TSLA | 2014-02-13 → 2023-01-31 | 9.0 | 3 | 52% | +1202% | +265% | 50% | -74% | -5% | +221% | +95% |
| CPRT | 2009-08-18 → 2021-01-26 | 11.4 | 3 | 27% | +1156% | +158% | 37% | -44% | -5% | +121% | +165% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 52; median capture 30%, median share of time held 44%, median round trips 5, median re-buy price vs the previous exit +29.9% (100% of re-entries above the exit price), median worst stock drawdown in the span -55% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 4 | 16% | +25288% | +32% | 5% | -48% | -12% | +74% | +707% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 54% | +9097% | +923% | 51% | -64% | -11% | +301% | +35% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 17 | 45% | +7747% | +66% | 12% | -69% | -27% | +86% | +25% |
| NFLX | 2009-10-28 → 2021-04-27 | 11.5 | 6 | 52% | +6510% | +195% | 26% | -82% | -17% | +126% | +48% |
| 6857.T | 2012-06-29 → 2026-12-31 | 14.5 | 2 | 10% | +5138% | +51% | 10% | -59% | -16% | +81% | +3371% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 6 | 56% | +5097% | +2904% | 86% | -85% | -23% | +680% | +18% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 38% | +3634% | -35% | -12% | -66% | -17% | +13% | +230% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 22% | +3376% | +770% | 61% | -72% | +31% | +159% | +121% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 9 | 41% | +3268% | +242% | 35% | -64% | -17% | +139% | +19% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 11 | 42% | +2783% | +119% | 23% | -59% | -18% | +45% | +17% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 33% | +2740% | +7% | 2% | -54% | -28% | +97% | +14% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 34% | +2436% | +360% | 47% | -66% | -22% | +386% | +22% |
| FTAI | 2019-11-05 → 2026-04-30 | 6.5 | 3 | 22% | +2244% | -30% | -11% | -73% | -34% | +46% | +1100% |
| FIX | 2020-10-13 → 2026-10-30 | 6.0 | 3 | 52% | +2145% | +450% | 55% | -46% | -9% | +147% | +125% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 14 | 47% | +1826% | +101% | 24% | -51% | -18% | +83% | +17% |
| PERSISTENT.NS | 2013-02-25 → 2024-04-26 | 11.2 | 3 | 19% | +1695% | +49% | 14% | -56% | -8% | +46% | +287% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +94% | 23% | -77% | -20% | +74% | +22% |
| TSLA | 2014-02-13 → 2022-10-31 | 8.7 | 3 | 43% | +1610% | +352% | 53% | -61% | -5% | +322% | +100% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 10 | 58% | +1578% | +316% | 51% | -51% | -14% | +119% | +19% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 5 | 45% | +1471% | +261% | 47% | -61% | -11% | +177% | +71% |
| XYZ | 2016-12-13 → 2021-11-30 | 5.0 | 4 | 67% | +1381% | +72% | 20% | -62% | -45% | +340% | +32% |
| NOVO-B.CO | 2010-12-30 → 2024-09-24 | 13.7 | 2 | 10% | +1367% | +14% | 5% | -46% | -4% | +18% | +1188% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 62% | +1331% | +5% | 2% | -48% | -14% | +15% | +70% |
| ULTA | 2010-08-20 → 2019-08-20 | 9.0 | 5 | 75% | +1299% | +666% | 77% | -39% | -6% | +318% | +19% |
| DXCM | 2013-11-13 → 2023-08-14 | 9.7 | 7 | 52% | +1275% | +346% | 57% | -58% | -16% | +108% | +28% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 3 | 10% | +1250% | +7% | 3% | -58% | -9% | +23% | +539% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 48% | +1178% | +180% | 40% | -48% | -23% | +105% | +27% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 60% | +1153% | +333% | 58% | -47% | -10% | +85% | +17% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 53; median capture 35%, median share of time held 45%, median round trips 5, median re-buy price vs the previous exit +29.7% (100% of re-entries above the exit price), median worst stock drawdown in the span -55% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 4 | 16% | +25288% | +32% | 5% | -48% | -12% | +74% | +707% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 53% | +9097% | +936% | 52% | -64% | -11% | +307% | +35% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 17 | 45% | +7747% | +66% | 12% | -69% | -27% | +86% | +25% |
| NFLX | 2009-10-28 → 2021-04-27 | 11.5 | 6 | 51% | +6510% | +509% | 43% | -82% | -17% | +216% | +48% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 6 | 56% | +5097% | +2904% | 86% | -85% | -23% | +680% | +18% |
| 6857.T | 2012-06-29 → 2026-11-20 | 14.4 | 2 | 9% | +4658% | +37% | 8% | -59% | -16% | +64% | +3371% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 37% | +3634% | -31% | -10% | -66% | -16% | +13% | +228% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 22% | +3376% | +770% | 61% | -72% | +31% | +159% | +121% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 9 | 41% | +3268% | +242% | 35% | -64% | -17% | +139% | +19% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 12 | 41% | +2783% | +57% | 13% | -59% | -20% | +45% | +18% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 33% | +2740% | +7% | 2% | -54% | -28% | +97% | +14% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 34% | +2436% | +360% | 47% | -66% | -22% | +386% | +22% |
| FTAI | 2019-11-05 → 2026-04-30 | 6.5 | 3 | 16% | +2244% | -45% | -19% | -73% | -42% | +46% | +1119% |
| FIX | 2020-10-13 → 2026-10-23 | 6.0 | 3 | 51% | +2014% | +418% | 54% | -46% | -9% | +145% | +125% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 14 | 47% | +1826% | +101% | 24% | -51% | -18% | +83% | +17% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 39% | +1738% | +385% | 54% | -61% | -5% | +353% | +100% |
| PERSISTENT.NS | 2013-02-25 → 2024-04-26 | 11.2 | 3 | 19% | +1695% | +49% | 14% | -56% | -8% | +46% | +287% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +94% | 23% | -77% | -20% | +74% | +22% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 10 | 58% | +1578% | +316% | 51% | -51% | -14% | +119% | +19% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 5 | 45% | +1471% | +261% | 47% | -61% | -11% | +177% | +71% |
| XYZ | 2016-12-13 → 2021-11-30 | 5.0 | 5 | 61% | +1381% | +35% | 11% | -62% | -45% | +317% | +30% |
| NOVO-B.CO | 2010-12-30 → 2024-09-24 | 13.7 | 2 | 10% | +1367% | +14% | 5% | -46% | -4% | +18% | +1188% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| ULTA | 2010-08-20 → 2019-08-20 | 9.0 | 5 | 75% | +1299% | +666% | 77% | -39% | -6% | +318% | +19% |
| DXCM | 2013-11-13 → 2023-08-14 | 9.7 | 7 | 51% | +1275% | +267% | 50% | -58% | -16% | +108% | +28% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 3 | 10% | +1250% | +7% | 3% | -58% | -9% | +23% | +539% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 48% | +1178% | +180% | 40% | -48% | -23% | +105% | +27% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 60% | +1153% | +333% | 58% | -47% | -10% | +85% | +17% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 55; median capture 31%, median share of time held 43%, median round trips 5, median re-buy price vs the previous exit +35.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 4 | 16% | +25288% | +32% | 5% | -48% | -12% | +74% | +707% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 53% | +9097% | +936% | 52% | -64% | -11% | +307% | +35% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 18 | 43% | +7747% | +27% | 5% | -69% | -28% | +75% | +23% |
| AXON | 2013-08-20 → 2025-09-08 | 12.1 | 13 | 41% | +6713% | +30% | 6% | -59% | -28% | +45% | +21% |
| NFLX | 2009-10-28 → 2021-04-27 | 11.5 | 6 | 50% | +6510% | +625% | 47% | -82% | -17% | +216% | +48% |
| NVDA | 2017-05-16 → 2026-11-05 | 9.5 | 5 | 48% | +5296% | +299% | 35% | -66% | -15% | +187% | +77% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 5 | 61% | +5097% | +3848% | 93% | -85% | -23% | +1115% | +11% |
| 6857.T | 2012-06-29 → 2026-11-20 | 14.4 | 4 | 10% | +4658% | +28% | 6% | -59% | -19% | +82% | +348% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +747% | 60% | -72% | +27% | +159% | +125% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 9 | 35% | +3268% | +118% | 22% | -64% | -17% | +139% | +30% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 35% | +2740% | +32% | 8% | -54% | -18% | +109% | +14% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 33% | +2436% | +385% | 49% | -66% | -22% | +412% | +22% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| FIX | 2020-10-13 → 2026-10-23 | 6.0 | 3 | 51% | +2014% | +418% | 54% | -46% | -9% | +145% | +125% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 46% | +1826% | +58% | 15% | -51% | -19% | +83% | +20% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 39% | +1738% | +385% | 54% | -61% | -5% | +353% | +100% |
| PERSISTENT.NS | 2013-02-25 → 2024-04-26 | 11.2 | 3 | 19% | +1695% | +49% | 14% | -56% | -8% | +46% | +287% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 13 | 55% | +1668% | +221% | 41% | -70% | -18% | +144% | +19% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 10 | 53% | +1626% | +80% | 21% | -77% | -20% | +74% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 57% | +1578% | +245% | 44% | -51% | -14% | +104% | +17% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 4 | 40% | +1471% | +271% | 48% | -61% | -11% | +177% | +83% |
| XYZ | 2016-12-13 → 2021-11-30 | 5.0 | 4 | 57% | +1381% | +43% | 13% | -62% | -45% | +317% | +32% |
| NOVO-B.CO | 2010-12-30 → 2024-09-24 | 13.7 | 3 | 10% | +1367% | +18% | 6% | -46% | -4% | +18% | +446% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| ULTA | 2010-08-20 → 2019-08-20 | 9.0 | 6 | 70% | +1299% | +434% | 64% | -39% | -23% | +279% | +26% |
| DXCM | 2013-11-13 → 2023-08-14 | 9.7 | 8 | 46% | +1275% | +335% | 56% | -58% | -16% | +108% | +27% |
| HEI | 2011-11-03 → 2024-12-24 | 13.1 | 3 | 10% | +1244% | +6% | 2% | -58% | -9% | +23% | +539% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 51% | +1178% | +172% | 39% | -48% | -23% | +98% | +27% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +319% | 57% | -47% | -10% | +81% | +17% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 21, 2009: 27, 2010: 30, 2011: 31, 2012: 43, 2013: 32, 2014: 34, 2015: 49, 2016: 44, 2017: 35, 2018: 42, 2019: 44, 2020: 44, 2021: 51, 2022: 60, 2023: 43, 2024: 63, 2025: 70, 2026: 59. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| TDG | 2008-11-28 | 2025-10-31 | 102 | 2008, 2009, 2010, 2012, 2013, 2014, 2015, 2016, 2019, 2020, 2024, 2025 |
| AMZN | 2008-11-28 | 2021-05-31 | 101 | 2008, 2009, 2010, 2011, 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| MPWR | 2009-01-30 | 2026-12-31 | 84 | 2009, 2014, 2015, 2016, 2017, 2018, 2020, 2021, 2022, 2026 |
| AXON | 2013-07-31 | 2026-06-30 | 83 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| MELI | 2010-12-31 | 2024-12-31 | 80 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| ANET | 2017-07-31 | 2026-12-31 | 79 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| NVDA | 2017-04-28 | 2026-12-31 | 79 | 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026 |
| BKNG | 2008-11-28 | 2025-10-31 | 74 | 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2024, 2025 |
| SHOP.TO | 2017-12-29 | 2026-12-31 | 73 | 2017, 2018, 2019, 2020, 2021, 2022, 2025, 2026 |
| DXCM | 2014-02-28 | 2022-03-31 | 70 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| NFLX | 2010-07-30 | 2020-01-31 | 67 | 2010, 2011, 2012, 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| AVGO | 2014-11-28 | 2026-12-31 | 67 | 2014, 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| GMAB.CO | 2014-01-31 | 2022-01-31 | 63 | 2014, 2015, 2016, 2017, 2018, 2020, 2021, 2022 |
| 2382.HK | 2014-04-30 | 2021-11-30 | 62 | 2014, 2015, 2016, 2017, 2018, 2019, 2021 |
| REGN | 2011-10-31 | 2024-02-29 | 61 | 2011, 2012, 2013, 2014, 2015, 2016, 2023, 2024 |
| URI | 2012-12-31 | 2025-02-28 | 61 | 2012, 2013, 2014, 2015, 2018, 2023, 2024, 2025 |
| CPRT | 2008-11-28 | 2021-05-31 | 61 | 2008, 2009, 2017, 2018, 2019, 2020, 2021 |
| 0700.HK | 2014-02-28 | 2019-01-31 | 60 | 2014, 2015, 2016, 2017, 2018, 2019 |
| FTNT | 2012-06-29 | 2023-10-31 | 59 | 2012, 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| SOLARINDS.NS | 2015-06-30 | 2026-04-30 | 59 | 2015, 2016, 2022, 2023, 2024, 2025, 2026 |
| VEEV | 2017-04-28 | 2022-01-31 | 58 | 2017, 2018, 2019, 2020, 2021, 2022 |
| ADBE | 2017-02-28 | 2021-11-30 | 58 | 2017, 2018, 2019, 2020, 2021 |
| AAPL | 2008-11-28 | 2016-01-29 | 56 | 2008, 2009, 2010, 2011, 2012, 2013, 2015, 2016 |
| META | 2014-12-31 | 2026-03-31 | 56 | 2014, 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| ULTA | 2010-08-31 | 2017-09-29 | 55 | 2010, 2011, 2012, 2013, 2016, 2017 |
| NVMI.TA | 2018-01-31 | 2026-08-31 | 53 | 2018, 2019, 2021, 2022, 2025, 2026 |
| TSLA | 2013-12-31 | 2022-12-30 | 49 | 2013, 2014, 2015, 2020, 2021, 2022 |
| GILD | 2008-11-28 | 2015-11-30 | 49 | 2008, 2009, 2010, 2013, 2014, 2015 |
| NOW | 2015-04-30 | 2025-08-29 | 48 | 2015, 2018, 2019, 2020, 2021, 2022, 2025 |
| PAGEIND.NS | 2014-08-29 | 2023-03-31 | 48 | 2014, 2015, 2016, 2017, 2018, 2019, 2022, 2023 |
| CRM | 2008-11-28 | 2020-05-29 | 47 | 2008, 2010, 2011, 2012, 2019, 2020 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| ILMN | 2008-11-28 | 2019-09-30 | 46 | 2008, 2009, 2010, 2014, 2015, 2016, 2019 |
| UTHR | 2008-11-28 | 2026-09-30 | 46 | 2008, 2009, 2010, 2014, 2015, 2016, 2026 |
| INCY | 2011-10-31 | 2026-12-31 | 45 | 2011, 2012, 2014, 2015, 2016, 2017, 2026 |
| HEI | 2011-10-31 | 2026-05-29 | 45 | 2011, 2012, 2017, 2018, 2019, 2020, 2026 |
| PANW | 2015-07-31 | 2025-05-30 | 44 | 2015, 2016, 2022, 2023, 2024, 2025 |
| SUZLON.NS | 2022-04-29 | 2025-11-28 | 44 | 2022, 2023, 2024, 2025 |
| NTRA | 2021-01-29 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| FTAI | 2018-04-30 | 2026-10-30 | 43 | 2018, 2024, 2025, 2026 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 16, 2009: 18, 2010: 19, 2011: 21, 2012: 26, 2013: 22, 2014: 24, 2015: 37, 2016: 31, 2017: 25, 2018: 33, 2019: 30, 2020: 30, 2021: 40, 2022: 41, 2023: 21, 2024: 34, 2025: 46, 2026: 43. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AMZN | 2008-11-28 | 2021-05-31 | 101 | 2008, 2009, 2010, 2011, 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| MELI | 2010-12-31 | 2024-12-31 | 80 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| DXCM | 2014-02-28 | 2022-03-31 | 70 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| NFLX | 2010-07-30 | 2020-01-31 | 67 | 2010, 2011, 2012, 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| AXON | 2014-11-28 | 2026-06-30 | 67 | 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| NVDA | 2017-07-31 | 2026-12-31 | 65 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| ANET | 2017-07-31 | 2026-12-31 | 63 | 2017, 2018, 2019, 2024, 2025, 2026 |
| SHOP.TO | 2018-10-31 | 2026-12-31 | 63 | 2018, 2019, 2020, 2021, 2022, 2025, 2026 |
| 2382.HK | 2014-04-30 | 2021-11-30 | 62 | 2014, 2015, 2016, 2017, 2018, 2019, 2021 |
| BKNG | 2008-11-28 | 2014-09-30 | 60 | 2008, 2009, 2010, 2011, 2012, 2013, 2014 |
| TDG | 2012-01-31 | 2025-10-31 | 59 | 2012, 2013, 2014, 2015, 2016, 2025 |
| VEEV | 2017-06-30 | 2022-01-31 | 56 | 2017, 2018, 2019, 2020, 2021, 2022 |
| AVGO | 2015-04-30 | 2026-12-31 | 56 | 2015, 2016, 2017, 2018, 2025, 2026 |
| AAPL | 2008-11-28 | 2016-01-29 | 56 | 2008, 2009, 2010, 2011, 2012, 2013, 2015, 2016 |
| ULTA | 2010-08-31 | 2017-09-29 | 55 | 2010, 2011, 2012, 2013, 2016, 2017 |
| FTNT | 2015-11-30 | 2023-10-31 | 49 | 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| TSLA | 2013-12-31 | 2022-12-30 | 49 | 2013, 2014, 2015, 2020, 2021, 2022 |
| MPWR | 2009-01-30 | 2022-11-30 | 47 | 2009, 2015, 2016, 2017, 2021, 2022 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| 0700.HK | 2015-04-30 | 2019-01-31 | 46 | 2015, 2016, 2017, 2018, 2019 |
| ILMN | 2008-11-28 | 2019-09-30 | 46 | 2008, 2009, 2010, 2014, 2015, 2016, 2019 |
| INCY | 2011-10-31 | 2026-12-31 | 45 | 2011, 2012, 2014, 2015, 2016, 2017, 2026 |
| NOW | 2018-09-28 | 2025-08-29 | 45 | 2018, 2019, 2020, 2021, 2022, 2025 |
| NTRA | 2021-01-29 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| FTAI | 2018-04-30 | 2026-10-30 | 43 | 2018, 2024, 2025, 2026 |
| ADBE | 2018-03-30 | 2021-07-30 | 41 | 2018, 2019, 2020, 2021 |
| REGN | 2012-12-31 | 2016-03-31 | 40 | 2012, 2013, 2014, 2015, 2016 |
| SMCI | 2011-08-31 | 2025-10-31 | 40 | 2011, 2012, 2015, 2016, 2024, 2025 |
| UTHR | 2008-11-28 | 2015-10-30 | 39 | 2008, 2009, 2010, 2014, 2015 |
| TEAM | 2018-12-31 | 2022-01-31 | 38 | 2018, 2019, 2020, 2021, 2022 |
| VBL.NS | 2019-11-29 | 2025-04-30 | 37 | 2019, 2020, 2022, 2023, 2024, 2025 |
| XYZ | 2018-10-31 | 2022-05-31 | 37 | 2018, 2019, 2020, 2021, 2022 |
| TWLO | 2019-04-30 | 2022-04-29 | 37 | 2019, 2020, 2021, 2022 |
| CPRT | 2009-03-31 | 2020-11-30 | 37 | 2009, 2017, 2018, 2019, 2020 |
| CNC | 2012-04-30 | 2016-12-30 | 36 | 2012, 2013, 2015, 2016 |
| CRM | 2008-11-28 | 2020-05-29 | 35 | 2008, 2010, 2011, 2012, 2019, 2020 |
| HTHT | 2016-11-30 | 2019-09-30 | 35 | 2016, 2017, 2018, 2019 |
| GMAB.CO | 2015-01-30 | 2021-10-29 | 34 | 2015, 2016, 2017, 2018, 2020, 2021 |
| CMG | 2010-12-31 | 2015-09-30 | 33 | 2010, 2011, 2012, 2015 |
| DIXON.NS | 2021-11-30 | 2026-03-31 | 32 | 2021, 2022, 2023, 2024, 2025, 2026 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 10, 2009: 15, 2010: 16, 2011: 14, 2012: 17, 2013: 16, 2014: 20, 2015: 21, 2016: 21, 2017: 18, 2018: 21, 2019: 15, 2020: 16, 2021: 16, 2022: 19, 2023: 17, 2024: 20, 2025: 18, 2026: 17. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| ULTA | 2010-08-31 | 2017-05-31 | 51 | 2010, 2011, 2012, 2013, 2016, 2017 |
| BKNG | 2008-11-28 | 2014-02-28 | 49 | 2008, 2009, 2010, 2011, 2012, 2014 |
| DXCM | 2014-02-28 | 2021-02-26 | 45 | 2014, 2015, 2016, 2019, 2020, 2021 |
| AMZN | 2008-12-31 | 2018-09-28 | 44 | 2008, 2009, 2010, 2011, 2016, 2017, 2018 |
| NFLX | 2010-07-30 | 2019-04-30 | 41 | 2010, 2011, 2014, 2015, 2016, 2017, 2018, 2019 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 40 | 2014, 2016, 2017, 2018 |
| TSLA | 2013-12-31 | 2022-09-30 | 38 | 2013, 2014, 2015, 2020, 2021, 2022 |
| SHOP.TO | 2018-10-31 | 2021-11-30 | 38 | 2018, 2019, 2020, 2021 |
| NVDA | 2017-07-31 | 2025-10-31 | 38 | 2017, 2018, 2021, 2022, 2024, 2025 |
| FIX | 2023-03-31 | 2026-12-31 | 37 | 2023, 2024, 2025, 2026 |
| AAPL | 2008-11-28 | 2012-11-30 | 36 | 2008, 2009, 2010, 2011, 2012 |
| VEEV | 2017-06-30 | 2020-11-30 | 35 | 2017, 2018, 2019, 2020 |
| MELI | 2010-12-31 | 2021-03-31 | 32 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021 |
| HTHT | 2016-11-30 | 2019-03-29 | 28 | 2016, 2017, 2018, 2019 |
| ILMN | 2008-11-28 | 2015-09-30 | 28 | 2008, 2009, 2014, 2015 |
| AVGO | 2015-04-30 | 2017-10-31 | 28 | 2015, 2016, 2017 |
| TDG | 2012-02-29 | 2016-06-30 | 26 | 2012, 2013, 2014, 2016 |
| FTAI | 2024-01-31 | 2026-03-31 | 25 | 2024, 2025, 2026 |
| AXON | 2014-12-31 | 2025-06-30 | 24 | 2014, 2015, 2019, 2020, 2024, 2025 |
| ANET | 2017-08-31 | 2024-12-31 | 24 | 2017, 2018, 2024 |
| PLTR | 2024-10-31 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| VBL.NS | 2022-10-31 | 2024-07-31 | 22 | 2022, 2023, 2024 |
| CMG | 2010-12-31 | 2012-09-28 | 21 | 2010, 2011, 2012 |
| TWLO | 2019-04-30 | 2020-12-31 | 21 | 2019, 2020 |
| REGN | 2012-12-31 | 2015-12-31 | 21 | 2012, 2013, 2014, 2015 |
| TFII.TO | 2012-07-31 | 2023-02-28 | 20 | 2012, 2013, 2022, 2023 |
| FTNT | 2019-04-30 | 2023-03-31 | 20 | 2019, 2020, 2022, 2023 |
| NOW | 2018-09-28 | 2020-10-30 | 20 | 2018, 2019, 2020 |
| TEAM | 2018-12-31 | 2020-06-30 | 19 | 2018, 2019, 2020 |
| TIINDIA.NS | 2022-04-29 | 2023-10-31 | 19 | 2022, 2023 |
| DIXON.NS | 2021-11-30 | 2025-04-30 | 19 | 2021, 2022, 2023, 2024, 2025 |
| GMAB.CO | 2015-01-30 | 2017-09-29 | 18 | 2015, 2016, 2017 |
| UTHR | 2008-12-31 | 2014-12-31 | 18 | 2008, 2009, 2010, 2014 |
| BSE.NS | 2024-06-28 | 2026-01-30 | 17 | 2024, 2025, 2026 |
| INCY | 2014-08-29 | 2016-06-30 | 17 | 2014, 2015, 2016 |
| POLYCAB.NS | 2022-11-30 | 2024-07-31 | 17 | 2022, 2023, 2024 |
| INSM | 2025-01-31 | 2026-11-30 | 17 | 2025, 2026 |
| CRDO | 2025-06-30 | 2026-10-30 | 17 | 2025, 2026 |
| MNST | 2012-01-31 | 2016-04-29 | 17 | 2012, 2013, 2016 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 10, 2009: 15, 2010: 16, 2011: 14, 2012: 17, 2013: 16, 2014: 20, 2015: 21, 2016: 21, 2017: 18, 2018: 21, 2019: 15, 2020: 16, 2021: 16, 2022: 19, 2023: 17, 2024: 20, 2025: 18, 2026: 17. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| ULTA | 2010-08-31 | 2017-05-31 | 51 | 2010, 2011, 2012, 2013, 2016, 2017 |
| BKNG | 2008-11-28 | 2014-02-28 | 49 | 2008, 2009, 2010, 2011, 2012, 2014 |
| DXCM | 2014-02-28 | 2021-02-26 | 45 | 2014, 2015, 2016, 2019, 2020, 2021 |
| AMZN | 2008-12-31 | 2018-09-28 | 44 | 2008, 2009, 2010, 2011, 2016, 2017, 2018 |
| NFLX | 2010-07-30 | 2019-04-30 | 41 | 2010, 2011, 2014, 2015, 2016, 2017, 2018, 2019 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 40 | 2014, 2016, 2017, 2018 |
| TSLA | 2013-12-31 | 2022-09-30 | 38 | 2013, 2014, 2015, 2020, 2021, 2022 |
| SHOP.TO | 2018-10-31 | 2021-11-30 | 38 | 2018, 2019, 2020, 2021 |
| NVDA | 2017-07-31 | 2025-10-31 | 38 | 2017, 2018, 2021, 2022, 2024, 2025 |
| FIX | 2023-03-31 | 2026-12-31 | 37 | 2023, 2024, 2025, 2026 |
| AAPL | 2008-11-28 | 2012-11-30 | 36 | 2008, 2009, 2010, 2011, 2012 |
| VEEV | 2017-06-30 | 2020-11-30 | 35 | 2017, 2018, 2019, 2020 |
| MELI | 2010-12-31 | 2021-03-31 | 32 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021 |
| HTHT | 2016-11-30 | 2019-03-29 | 28 | 2016, 2017, 2018, 2019 |
| ILMN | 2008-11-28 | 2015-09-30 | 28 | 2008, 2009, 2014, 2015 |
| AVGO | 2015-04-30 | 2017-10-31 | 28 | 2015, 2016, 2017 |
| TDG | 2012-02-29 | 2016-06-30 | 26 | 2012, 2013, 2014, 2016 |
| FTAI | 2024-01-31 | 2026-03-31 | 25 | 2024, 2025, 2026 |
| AXON | 2014-12-31 | 2025-06-30 | 24 | 2014, 2015, 2019, 2020, 2024, 2025 |
| ANET | 2017-08-31 | 2024-12-31 | 24 | 2017, 2018, 2024 |
| PLTR | 2024-10-31 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| VBL.NS | 2022-10-31 | 2024-07-31 | 22 | 2022, 2023, 2024 |
| CMG | 2010-12-31 | 2012-09-28 | 21 | 2010, 2011, 2012 |
| TWLO | 2019-04-30 | 2020-12-31 | 21 | 2019, 2020 |
| REGN | 2012-12-31 | 2015-12-31 | 21 | 2012, 2013, 2014, 2015 |
| TFII.TO | 2012-07-31 | 2023-02-28 | 20 | 2012, 2013, 2022, 2023 |
| FTNT | 2019-04-30 | 2023-03-31 | 20 | 2019, 2020, 2022, 2023 |
| NOW | 2018-09-28 | 2020-10-30 | 20 | 2018, 2019, 2020 |
| TEAM | 2018-12-31 | 2020-06-30 | 19 | 2018, 2019, 2020 |
| TIINDIA.NS | 2022-04-29 | 2023-10-31 | 19 | 2022, 2023 |
| DIXON.NS | 2021-11-30 | 2025-04-30 | 19 | 2021, 2022, 2023, 2024, 2025 |
| GMAB.CO | 2015-01-30 | 2017-09-29 | 18 | 2015, 2016, 2017 |
| UTHR | 2008-12-31 | 2014-12-31 | 18 | 2008, 2009, 2010, 2014 |
| BSE.NS | 2024-06-28 | 2026-01-30 | 17 | 2024, 2025, 2026 |
| INCY | 2014-08-29 | 2016-06-30 | 17 | 2014, 2015, 2016 |
| POLYCAB.NS | 2022-11-30 | 2024-07-31 | 17 | 2022, 2023, 2024 |
| INSM | 2025-01-31 | 2026-11-30 | 17 | 2025, 2026 |
| CRDO | 2025-06-30 | 2026-10-30 | 17 | 2025, 2026 |
| MNST | 2012-01-31 | 2016-04-29 | 17 | 2012, 2013, 2016 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 10, 2009: 20, 2010: 20, 2011: 20, 2012: 18, 2013: 20, 2014: 20, 2015: 18, 2016: 20, 2017: 21, 2018: 19, 2019: 17, 2020: 18, 2021: 19, 2022: 28, 2023: 19, 2024: 21, 2025: 17, 2026: 15. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| SHOP.TO | 2017-12-29 | 2021-11-30 | 48 | 2017, 2018, 2019, 2020, 2021 |
| NVDA | 2017-04-28 | 2025-09-30 | 45 | 2017, 2018, 2021, 2022, 2023, 2024, 2025 |
| BKNG | 2008-11-28 | 2012-07-31 | 45 | 2008, 2009, 2010, 2011, 2012 |
| DXCM | 2014-02-28 | 2021-02-26 | 40 | 2014, 2015, 2016, 2019, 2020, 2021 |
| ULTA | 2010-09-30 | 2017-05-31 | 39 | 2010, 2011, 2012, 2013, 2016, 2017 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 37 | 2014, 2016, 2017, 2018 |
| GMAB.CO | 2014-01-31 | 2017-09-29 | 37 | 2014, 2015, 2016, 2017 |
| TSLA | 2013-12-31 | 2022-07-29 | 36 | 2013, 2014, 2015, 2020, 2021, 2022 |
| NFLX | 2010-07-30 | 2019-04-30 | 36 | 2010, 2011, 2014, 2016, 2017, 2018, 2019 |
| FIX | 2023-03-31 | 2026-12-31 | 33 | 2023, 2024, 2025, 2026 |
| SOLARINDS.NS | 2015-06-30 | 2024-04-30 | 33 | 2015, 2016, 2022, 2023, 2024 |
| AMZN | 2008-12-31 | 2017-05-31 | 31 | 2008, 2009, 2010, 2011, 2016, 2017 |
| AVGO | 2014-11-28 | 2017-10-31 | 30 | 2014, 2015, 2016, 2017 |
| SUZLON.NS | 2022-04-29 | 2025-05-30 | 30 | 2022, 2023, 2024, 2025 |
| REGN | 2011-10-31 | 2014-03-31 | 29 | 2011, 2012, 2013, 2014 |
| VEEV | 2017-04-28 | 2020-10-30 | 29 | 2017, 2018, 2019, 2020 |
| GILD | 2008-11-28 | 2014-11-28 | 29 | 2008, 2009, 2013, 2014 |
| HTHT | 2016-11-30 | 2019-03-29 | 27 | 2016, 2017, 2018, 2019 |
| MELI | 2010-12-31 | 2021-01-29 | 25 | 2010, 2011, 2017, 2018, 2019, 2020, 2021 |
| AXON | 2013-07-31 | 2020-02-28 | 25 | 2013, 2014, 2015, 2019, 2020 |
| PLTR | 2024-10-31 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2023-09-29 | 24 | 2017, 2018, 2022, 2023 |
| TDG | 2008-11-28 | 2020-02-28 | 24 | 2008, 2009, 2010, 2012, 2013, 2020 |
| ILMN | 2008-12-31 | 2015-02-27 | 22 | 2008, 2009, 2014, 2015 |
| TEAM | 2018-09-28 | 2020-06-30 | 22 | 2018, 2019, 2020 |
| APP | 2024-11-29 | 2026-07-31 | 21 | 2024, 2025, 2026 |
| FTAI | 2024-01-31 | 2026-02-27 | 21 | 2024, 2025, 2026 |
| VBL.NS | 2022-10-31 | 2024-06-28 | 21 | 2022, 2023, 2024 |
| TWLO | 2019-04-30 | 2020-11-30 | 20 | 2019, 2020 |
| TSCO | 2011-09-30 | 2013-04-30 | 19 | 2011, 2012, 2013 |
| TIINDIA.NS | 2022-02-28 | 2023-09-29 | 19 | 2022, 2023 |
| CRDO | 2025-02-28 | 2026-10-30 | 19 | 2025, 2026 |
| 6857.T | 2020-01-31 | 2026-12-31 | 18 | 2020, 2021, 2025, 2026 |
| URI | 2012-12-31 | 2014-10-31 | 17 | 2012, 2013, 2014 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| 000660.KS | 2018-03-30 | 2026-12-31 | 17 | 2018, 2026 |
| BSE.NS | 2024-04-30 | 2025-08-29 | 17 | 2024, 2025 |
| AAPL | 2009-01-30 | 2012-11-30 | 16 | 2009, 2010, 2011, 2012 |
| CMG | 2010-12-31 | 2012-06-29 | 16 | 2010, 2011, 2012 |
| MNST | 2012-01-31 | 2016-06-30 | 15 | 2012, 2016 |

**Stock-level V-shape channel** (the storm rule's credit gate — HY OAS +1.5 points since the index peak, then 5% under its 1-month high — with each stock's own confirmation, stop and exit; a fall of 25%+ from the stock's own peak; one trade per stock per episode). Leverage variants: 1x all; 2x on the list's quality top quartile; 2x all; 3x top quartile; 3x top quartile + 2x rest; stop-sized (3x if the stop is within 5%, else 2x).

Episodes for G15.Q75.G67 (names on the list at entry; returns unlevered, per trade):

| Episode (index peak) | Trades | via third / double bottom | Median fall | Median stop gap | Win rate | Avg return | Median return | Stopped | Exit at peak | Kept on at 1x after | Top-quartile names | Median days |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018-08-29 | 19 | 11 / 8 | 43% | 6.3% | 53% | +13.7% | +6.4% | 9 | 9 | 6 | 2 | 77 |
| 2020-02-19 | 30 | 22 / 8 | 38% | 7.8% | 63% | +19.9% | +21.8% | 11 | 19 | 10 | 9 | 22 |
| 2025-02-19 | 34 | 26 / 8 | 40% | 3.9% | 44% | +17.0% | -1.7% | 19 | 14 | 13 | 7 | 30 |

The trades, G15.Q75.G67 (multiplier under '2x top-quartile'):

| Episode | Ticker | Stock peak (date) | Low (date) | Fall | Via | Entry (date, price) | Stop gap | Exit (date, price) | Reason | Return | Top quartile | Mult |
|---|---|---|---|---:|---|---|---:|---|---|---:|---|---:|
| 2018-08-29 | SHREECEM.NS | 296.26 (2018-01-10) | 178.04 (2018-10-30) | 40% | third | 2019-01-04, 230.83 | 5.8% | 2019-01-14, 213.50 | stop | -7.5% |  | 1x |
| 2018-08-29 | ZS | 47.26 (2018-08-27) | 32.25 (2018-11-20) | 32% | third | 2019-01-04, 41.77 | 10.8% | 2019-01-31, 48.37 | peak | +15.8% |  | 1x |
| 2018-08-29 | PANW | 38.54 (2018-08-29) | 27.24 (2018-11-19) | 29% | db | 2019-01-04, 30.73 | 7.8% | 2019-02-25, 38.98 | peak | +26.8% |  | 1x |
| 2018-08-29 | GMAB.CO | 235.06 (2017-09-08) | 121.07 (2018-10-25) | 48% | third | 2019-01-07, 167.25 | 4.9% | 2019-01-15, 158.86 | stop | -5.0% |  | 1x |
| 2018-08-29 | MPWR | 139.97 (2018-08-29) | 97.79 (2018-10-24) | 30% | db | 2019-01-07, 109.23 | 8.4% | 2019-04-10, 140.51 | peak | +28.6% |  | 1x |
| 2018-08-29 | AMZN | 99.90 (2018-08-29) | 67.20 (2018-12-24) | 33% | third | 2019-01-07, 81.48 | 4.1% | 2019-07-10, 100.87 | peak | +23.8% |  | 1x |
| 2018-08-29 | NFLX | 41.90 (2018-07-09) | 23.39 (2018-12-24) | 44% | third | 2019-01-07, 31.53 | 6.3% | 2019-08-23, 29.14 | stop | -7.6% |  | 1x |
| 2018-08-29 | XYZ | 85.70 (2018-08-29) | 50.72 (2018-12-24) | 41% | db | 2019-01-07, 60.72 | 13.7% | 2020-01-07, 64.59 | time | +6.4% |  | 1x |
| 2018-08-29 | SHRIRAMFIN.NS | 4.21 (2018-04-13) | 2.19 (2018-10-08) | 48% | third | 2019-01-08, 2.95 | 2.8% | 2019-01-17, 2.78 | stop | -5.7% |  | 1x |
| 2018-08-29 | MCHP | 43.78 (2018-06-06) | 26.09 (2018-10-24) | 40% | third | 2019-01-10, 32.77 | 2.4% | 2019-01-14, 31.76 | stop | -3.1% |  | 1x |
| 2018-08-29 | 0700.HK | 53.12 (2018-01-23) | 28.20 (2018-10-30) | 47% | third | 2019-01-10, 36.82 | 0.8% | 2019-01-14, 36.00 | stop | -2.2% |  | 1x |
| 2018-08-29 | P | 26.56 (2018-08-24) | 14.80 (2018-12-24) | 44% | db | 2019-01-18, 17.77 | 13.2% | 2019-06-27, 15.35 | stop | -13.6% |  | 1x |
| 2018-08-29 | LITE | 73.20 (2018-03-14) | 37.50 (2018-11-12) | 49% | db | 2019-01-18, 47.03 | 20.2% | 2019-11-27, 73.91 | peak | +57.2% | yes | 2x |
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
| 2020-02-19 | GOOGL | 75.47 (2020-02-19) | 52.17 (2020-03-23) | 31% | db | 2020-04-06, 58.56 | 7.6% | 2020-07-10, 76.17 | peak | +30.1% | yes | 2x |
| 2020-02-19 | WDAY | 224.30 (2019-07-11) | 113.87 (2020-03-18) | 49% | db | 2020-04-08, 142.11 | 18.3% | 2020-08-28, 243.88 | peak | +71.6% | yes | 2x |
| 2020-02-19 | FIX | 55.35 (2019-04-16) | 28.96 (2020-03-23) | 48% | db | 2020-04-09, 36.58 | 17.2% | 2020-04-20, 29.82 | stop | -18.5% |  | 1x |
| 2020-02-19 | META | 220.94 (2020-01-29) | 144.51 (2020-03-16) | 35% | third | 2020-04-09, 173.40 | 2.0% | 2020-04-21, 169.05 | stop | -2.5% |  | 1x |
| 2020-02-19 | XYZ | 85.24 (2020-02-19) | 38.09 (2020-03-20) | 55% | third | 2020-04-09, 59.21 | 9.1% | 2020-06-02, 88.00 | peak | +48.6% |  | 1x |
| 2020-02-19 | CRM | 188.73 (2020-02-19) | 121.63 (2020-03-16) | 36% | third | 2020-04-09, 151.23 | 4.8% | 2020-07-06, 193.47 | peak | +27.9% | yes | 2x |
| 2020-02-19 | NOW | 71.54 (2020-02-19) | 49.91 (2020-04-03) | 30% | third | 2020-04-15, 59.18 | 3.5% | 2020-05-05, 74.13 | peak | +25.3% | yes | 2x |
| 2020-02-19 | INSM | 33.98 (2020-02-05) | 13.63 (2020-03-23) | 60% | db | 2020-04-17, 19.33 | 27.0% | 2020-09-16, 34.50 | peak | +78.5% |  | 1x |
| 2020-02-19 | VBL.NS | 1.04 (2020-01-24) | 0.61 (2020-04-03) | 42% | db | 2020-04-20, 0.74 | 14.2% | 2020-12-08, 1.05 | peak | +41.2% |  | 1x |
| 2020-02-19 | P | 23.38 (2019-04-03) | 8.76 (2020-03-18) | 63% | third | 2020-04-27, 14.24 | 4.3% | 2020-05-01, 13.37 | stop | -6.1% |  | 1x |
| 2020-02-19 | HCLTECH.NS | 6.77 (2020-02-14) | 4.08 (2020-04-03) | 40% | third | 2020-04-30, 5.60 | 11.2% | 2020-07-23, 6.79 | peak | +21.2% |  | 1x |
| 2020-02-19 | FUTU | 17.90 (2019-04-01) | 8.02 (2020-03-23) | 55% | third | 2020-05-11, 11.83 | 4.3% | 2020-06-02, 18.22 | peak | +54.1% |  | 1x |
| 2025-02-19 | BSE.NS | 22.99 (2025-01-16) | 14.45 (2025-03-11) | 37% | third | 2025-04-09, 21.27 | 18.7% | 2025-04-21, 24.33 | peak | +14.4% |  | 1x |
| 2025-02-19 | VBL.NS | 7.99 (2024-07-29) | 4.96 (2025-02-28) | 38% | third | 2025-04-09, 6.21 | 3.9% | 2025-05-08, 5.73 | stop | -7.7% |  | 1x |
| 2025-02-19 | GMRAIRPORT.NS | 1.21 (2024-07-31) | 0.79 (2025-02-27) | 35% | third | 2025-04-09, 0.99 | 5.9% | 2026-03-23, 0.90 | stop | -9.1% |  | 1x |
| 2025-02-19 | CRWD | 113.84 (2025-02-18) | 77.21 (2025-03-10) | 32% | third | 2025-04-11, 94.47 | 5.3% | 2025-05-23, 113.90 | peak | +20.6% |  | 1x |
| 2025-02-19 | AXON | 710.01 (2025-02-18) | 496.65 (2025-02-25) | 30% | third | 2025-04-14, 574.83 | 1.2% | 2025-04-17, 559.53 | stop | -2.7% |  | 1x |
| 2025-02-19 | NTRA | 177.00 (2025-02-05) | 132.23 (2025-04-08) | 25% | third | 2025-04-14, 148.45 | 0.9% | 2025-04-21, 142.23 | stop | -4.2% |  | 1x |
| 2025-02-19 | TOST | 43.54 (2024-11-29) | 30.03 (2025-04-08) | 31% | third | 2025-04-15, 34.85 | 0.9% | 2025-04-16, 34.29 | stop | -1.6% |  | 1x |
| 2025-02-19 | PLTR | 124.62 (2025-02-18) | 74.01 (2025-04-04) | 41% | third | 2025-04-15, 98.40 | 7.6% | 2025-04-21, 90.80 | stop | -7.7% | yes | 2x |
| 2025-02-19 | ZS | 242.49 (2024-02-27) | 174.67 (2025-04-04) | 28% | third | 2025-04-15, 204.64 | 3.6% | 2025-04-21, 193.70 | stop | -5.3% | yes | 2x |
| 2025-02-19 | POLICYBZR.NS | 25.82 (2025-01-03) | 15.25 (2025-03-13) | 41% | third | 2025-04-16, 19.24 | 2.4% | 2025-04-25, 18.70 | stop | -2.8% |  | 1x |
| 2025-02-19 | RBLX | 75.47 (2025-02-05) | 51.22 (2025-04-08) | 32% | third | 2025-04-21, 59.91 | 1.0% | 2025-05-13, 77.02 | peak | +28.6% |  | 1x |
| 2025-02-19 | ETERNAL.NS | 3.58 (2024-12-06) | 2.31 (2025-03-13) | 36% | third | 2025-04-22, 2.79 | 2.1% | 2025-04-25, 2.68 | stop | -3.8% |  | 1x |
| 2025-02-19 | UBSG.SW | 33.35 (2025-01-29) | 24.13 (2025-04-09) | 28% | third | 2025-04-22, 27.74 | 1.9% | 2025-07-02, 33.73 | peak | +21.6% |  | 1x |
| 2025-02-19 | GRAB | 5.67 (2024-11-21) | 3.48 (2025-04-07) | 39% | third | 2025-04-23, 4.38 | 3.9% | 2025-09-12, 6.00 | peak | +37.0% |  | 1x |
| 2025-02-19 | HOOD | 65.28 (2025-02-14) | 34.17 (2025-04-08) | 48% | third | 2025-04-24, 48.15 | 7.5% | 2025-05-27, 66.02 | peak | +37.1% |  | 1x |
| 2025-02-19 | TEAM | 322.94 (2025-02-10) | 183.84 (2025-04-08) | 43% | db | 2025-04-24, 225.08 | 14.3% | 2025-06-20, 189.53 | stop | -15.8% |  | 1x |
| 2025-02-19 | SNOW | 234.03 (2024-02-27) | 130.53 (2025-04-04) | 44% | db | 2025-04-24, 158.66 | 13.7% | 2025-08-28, 241.00 | peak | +51.9% |  | 1x |
| 2025-02-19 | NOW | 234.08 (2025-01-28) | 144.33 (2025-04-04) | 38% | db | 2025-04-24, 187.71 | 19.5% | 2026-01-02, 147.45 | stop | -21.4% |  | 1x |
| 2025-02-19 | SHOP.TO | 129.33 (2025-02-18) | 77.15 (2025-04-08) | 40% | third | 2025-04-25, 97.18 | 2.7% | 2025-05-06, 93.50 | stop | -3.8% |  | 1x |
| 2025-02-19 | RKLB | 31.57 (2025-01-23) | 16.37 (2025-04-04) | 48% | third | 2025-04-25, 22.38 | 4.2% | 2025-05-09, 20.51 | stop | -8.4% |  | 1x |
| 2025-02-19 | ALNY | 300.55 (2024-10-16) | 224.32 (2025-04-08) | 25% | db | 2025-04-25, 251.56 | 10.0% | 2025-05-30, 304.56 | peak | +21.1% |  | 1x |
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
| 2025-02-19 | MDB | 451.52 (2024-02-23) | 145.85 (2025-04-08) | 68% | db | 2025-06-05, 225.38 | 32.7% | 2026-06-08, 352.56 | time | +56.4% |  | 1x |
| 2025-02-19 | LLY | 945.62 (2024-08-30) | 706.82 (2025-05-23) | 25% | third | 2025-06-11, 800.81 | 1.8% | 2025-06-17, 783.61 | stop | -2.1% | yes | 2x |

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
| PLTR | 2024 | 2023-05-31 | 2023-05-31 | +1347% |
| CRDO | 2025 | 2022-11-30 | 2025-06-30 | +227% |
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
| ORLY | 2015 | 2009-07-31 | 2010-04-30 | +3209% |
| MA | 2015 | 2007-12-31 | 2007-12-31 | +3409% |
| ADBE | 2016 | 2007-12-31 | 2012-01-31 | +2124% |
| ISRG | 2018 | 2007-12-31 | 2007-12-31 | +1601% |
| MSFT | 2016 | 2007-12-31 | 2007-12-31 | +2091% |

## 6. Data coverage

- FMP symbols requested: 804; with income statements: 803; with ≥ 40 quarters (10y): 694; median first quarter: 2000-03-31; median earnings rows: 104
- Tickers with usable quarters: 803; median quarters per ticker: 105; earliest usable quarter overall: 1985-01-31

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
