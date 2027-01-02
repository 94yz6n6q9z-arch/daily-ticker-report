# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-02 04:28 UTC · 181 month-ends 2011-12-30 → 2026-12-31 · 1047 tickers with prices · 1069 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 11119 | +0.4% | +1.3% | +2.9% | +6.6% | 50% | +19.9% | +1.2% |
| 2 | 11317 | +0.1% | +0.4% | +1.1% | +2.9% | 49% | +16.1% | -2.5% |
| 3 | 11382 | +0.2% | +0.5% | +0.7% | +1.4% | 48% | +14.7% | -4.0% |
| 4 | 11463 | +0.2% | +0.8% | +1.7% | +3.7% | 51% | +17.0% | -1.7% |
| 5 | 11439 | +0.4% | +0.8% | +1.3% | +3.4% | 51% | +16.7% | -1.9% |
| 6 | 11373 | +0.4% | +1.3% | +2.7% | +5.9% | 54% | +19.2% | +0.5% |
| 7 | 11398 | +0.4% | +1.2% | +2.8% | +6.5% | 54% | +19.8% | +1.1% |
| 8 | 11307 | +0.6% | +1.8% | +3.4% | +6.5% | 53% | +19.8% | +1.2% |
| 9 | 11237 | +0.6% | +1.6% | +3.8% | +7.9% | 56% | +21.1% | +2.5% |
| 10 | 11051 | +0.8% | +2.3% | +4.6% | +9.1% | 55% | +22.6% | +3.8% |

Top decile minus bottom decile, 12M excess return: **+2.5 pp**; rank correlation of decile vs 12M excess: **0.64**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 104747 | 13.0% | 2.9% | 4.4% |
| Score decile 10 | 10224 | 18.7% | 4.6% | 7.0% |
| Score decile 1 | 10299 | 15.0% | 4.1% | 4.8% |
| Score top quintile ∩ buy state | 7511 | 18.4% | 4.8% | 6.5% |
| Score top decile ∩ buy state | 3971 | 18.9% | 5.7% | 7.6% |
| Financials lane top decile ∩ buy state | 695 | 16.5% | 1.6% | 2.4% |
| Current gates proxy | 10803 | 17.8% | 5.3% | 7.8% |
| Inflection (buy state + accelerating growth) | 13623 | 16.6% | 4.2% | 5.3% |
| Score top quintile ∩ buy state OR Inflection | 17157 | 16.3% | 3.8% | 5.1% |
| Buy state, any score (all tickers) | 42894 | 13.5% | 3.1% | 4.3% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +11.5% / 59% (n=5462)
- 2020–22: +3.1% / 49% (n=2279)
- 2023–26: +9.4% / 51% (n=2483)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 53570 | +0.5% / +0.2% | 51% | +1.5% / +0.6% | 52% | +6.1% / +1.4% | 52% | +0.1% | +0.5% |
| Caution | 29046 | +0.3% / +0.2% | 51% | +0.8% / +0.1% | 50% | +3.5% / -0.2% | 50% | -0.0% | -1.1% |
| Ignition | 13 | +4.4% / +2.4% | 69% | +11.7% / +3.6% | 54% | +29.6% / +3.2% | 58% | +4.5% | +25.7% |
| Pullback-buy | 223 | +0.6% / -0.5% | 48% | +1.7% / -0.2% | 50% | +6.5% / +1.7% | 53% | +0.5% | +1.7% |
| Breakout | 5724 | +0.3% / +0.1% | 50% | +0.8% / -0.4% | 49% | +6.6% / +1.2% | 52% | +0.0% | +2.6% |
| Confirmed trend | 40406 | +0.4% / +0.1% | 50% | +1.0% / +0.0% | 50% | +5.8% / +0.9% | 51% | +0.1% | +1.9% |
| Base | 45668 | +0.1% / -0.0% | 50% | +0.5% / -0.1% | 50% | +2.1% / -0.4% | 49% | -0.2% | -1.9% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 5820 | +0.8% | +2.5% | +9.6% | 58% |
| Caution | 3570 | +0.5% | +1.9% | +7.5% | 54% |
| Pullback-buy | 53 | +4.1% | +4.6% | +9.7% | 64% |
| Breakout | 1004 | +0.6% | +1.2% | +10.6% | 55% |
| Confirmed trend | 6917 | +0.7% | +2.2% | +9.6% | 55% |
| Base | 4949 | +0.6% | +1.3% | +5.9% | 55% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2011-12-30 → 2026-11-30 (180 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +13.3% | +19.2% | 0.75 | -29.9% | 53% | 5 |
| Financials lane: top quintile ∩ Buy state | +13.1% | +16.9% | 0.81 | -37.3% | 61% | 9 |
| Score top decile | +22.6% | +18.0% | 1.23 | -37.2% | 71% | 61 |
| Score top quintile ∩ Buy state | +22.6% | +17.9% | 1.24 | -33.1% | 66% | 44 |
| Score top decile ∩ Buy state | +25.3% | +18.8% | 1.31 | -28.6% | 67% | 23 |
| Score top decile ∩ Confirmed trend | +26.7% | +19.1% | 1.35 | -26.7% | 69% | 20 |
| Buy state only (all tickers) | +17.7% | +14.0% | 1.24 | -20.0% | 71% | 256 |
| Inflection (buy state + accelerating growth) | +21.0% | +16.3% | 1.26 | -30.2% | 65% | 81 |
| Score top quintile ∩ Buy state OR Inflection | +20.6% | +15.7% | 1.28 | -29.5% | 66% | 102 |
| Current gates proxy (beat≥2Q, rev≥20%) | +26.4% | +17.8% | 1.41 | -23.9% | 69% | 67 |
| 12-1 momentum top decile (all) | +25.9% | +18.1% | 1.37 | -21.8% | 72% | 97 |
| Scored universe (equal weight) | +17.9% | +15.0% | 1.18 | -26.7% | 68% | 624 |
| All tickers (equal weight) | +16.7% | +14.9% | 1.12 | -25.1% | 69% | 964 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +24.4% | +18.3% | 1.30 | -25.5% | 63% | 23 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +25.2% | +18.6% | 1.31 | -27.6% | 64% | 20 |
| Score top decile + NDX storm-warning regime | +22.4% | +16.3% | 1.33 | -20.5% | 68% | 61 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +20.8% | +15.3% | 1.32 | -18.7% | 62% | 81 |
| Scored universe (equal weight) + NDX storm-warning regime | +17.5% | +13.4% | 1.28 | -18.7% | 64% | 624 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +24.8% | +18.5% | 1.30 | -23.5% | 63% | 23 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +25.5% | +18.7% | 1.32 | -25.9% | 64% | 20 |
| Score top decile + NDX storm-warning, all-or-nothing | +22.7% | +16.5% | 1.33 | -21.2% | 68% | 61 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +20.8% | +15.5% | 1.31 | -20.8% | 62% | 81 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +17.5% | +13.8% | 1.25 | -23.8% | 65% | 624 |
| S&P 500 | +12.4% | +13.9% | 0.91 | -24.8% | 66% |  |
| S&P 500 + NDX storm-warning regime | +12.3% | +12.5% | 0.99 | -19.1% | 63% |  |
| MSCI ACWI (ETF) | +10.9% | +13.6% | 0.83 | -25.7% | 66% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **1375** across 731 tickers (1055 episodes in names with fundamentals). Median gain 178%, median length 616 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 1375 | 94% | **79%** | 45% | 47% |
| Technical buy state (any) | with fundamentals | 1055 | 95% | **79%** | 46% | 47% |
| Score top quintile | with fundamentals | 1055 | 52% | **42%** | 34% |  |
| Score top quintile ∩ buy state | with fundamentals | 1055 | 45% | **32%** | 18% | 34% |
| Current gates proxy | with fundamentals | 1055 | 40% | **26%** | 19% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 1055 | 80% | **57%** | 31% | 39% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 1055 | 83% | **62%** | 34% | 41% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=1333): median drawdown from peak when the state first turned Caution/Exit **-18%**; median worst drawdown in the 12 months after the peak -38%; episodes with no Caution/Exit within the sample: 3%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2011 | 1 | 0% | 100% | 100% | 100% |
| 2012 | 88 | 32% | 58% | 61% | 89% |
| 2013 | 29 | 48% | 55% | 59% | 90% |
| 2014 | 12 | 42% | 58% | 67% | 92% |
| 2015 | 18 | 56% | 83% | 89% | 100% |
| 2016 | 76 | 34% | 68% | 72% | 87% |
| 2017 | 25 | 52% | 76% | 80% | 92% |
| 2018 | 27 | 70% | 93% | 96% | 100% |
| 2019 | 46 | 63% | 72% | 83% | 87% |
| 2020 | 369 | 17% | 46% | 49% | 70% |
| 2021 | 9 | 11% | 33% | 33% | 44% |
| 2022 | 112 | 49% | 64% | 70% | 79% |
| 2023 | 70 | 37% | 71% | 74% | 87% |
| 2024 | 69 | 46% | 71% | 80% | 88% |
| 2025 | 87 | 20% | 52% | 55% | 82% |
| 2026 | 17 | 0% | 0% | 0% | 6% |

**The 25 largest episodes (names with fundamentals):**

| Ticker | Start | Peak | Gain | Score+state flag | Captured | Inflection flag | Captured | Union caught | Exit drawdown |
|---|---|---|---:|---|---:|---|---:|---|---:|
| SHOP.TO | 2016-01-13 | 2021-11-19 | +7789% | 2017-01-31 | 42% | 2016-07-29 | 63% | yes | -20% |
| SMCI | 2020-03-18 | 2024-03-13 | +7335% | 2022-08-31 | 24% | 2021-02-26 | 48% | yes | -34% |
| FIX | 2020-03-16 | 2026-06-22 | +6683% | 2021-01-29 | 56% | 2021-01-29 | 56% | yes | -25% |
| SNDK | 2025-02-13 | 2026-06-25 | +6386% | 2026-05-29 | 1% | 2026-01-30 | 5% | yes | -48% |
| 285A.T | 2024-12-18 | 2026-06-22 | +6359% | 2026-05-29 | 1% | 2026-02-27 | 6% | yes | -57% |
| DIM.PA | 2012-03-22 | 2021-09-10 | +5991% | 2013-07-31 | 43% | 2015-10-30 | 17% | yes | -16% |
| VIPS | 2012-03-23 | 2015-04-10 | +5355% | 2013-03-29 | 17% | 2013-03-29 | 17% | yes | -26% |
| CLS.TO | 2022-08-26 | 2026-06-02 | +4284% | 2025-07-31 | 3% | 2024-04-30 | 23% | yes | -30% |
| VRT | 2022-06-13 | 2026-05-14 | +3915% | 2023-10-31 | 22% | 2023-04-28 | 62% | yes | -36% |
| APP | 2022-09-21 | 2025-12-22 | +3370% | 2024-02-29 | 33% | 2023-07-31 | 66% | yes | -36% |
| CVNA | 2017-04-28 | 2021-08-10 | +3234% | – |  | 2018-04-30 | 41% | yes | -18% |
| SE | 2018-03-14 | 2021-10-19 | +3191% | 2019-08-30 | 33% | 2019-02-28 | 50% | yes | -22% |
| 000660.KS | 2023-03-15 | 2026-06-22 | +3132% | 2025-06-30 | 25% | 2023-10-31 | 69% | yes | -37% |
| CRDO | 2022-05-10 | 2026-06-22 | +3111% | 2025-06-30 | 7% | 2023-01-31 | 53% | yes | -32% |
| RKLB | 2023-10-11 | 2026-05-27 | +3010% | 2025-12-31 | 4% | 2024-09-30 | 48% | yes | -32% |
| NEM.DE | 2012-07-26 | 2020-06-03 | +2906% | 2012-12-31 | 78% | – |  | yes | 1% |
| 2382.HK | 2013-11-08 | 2018-06-12 | +2650% | 2014-06-30 | 57% | 2014-06-30 | 57% | yes | -25% |
| LONN.SW | 2012-05-22 | 2021-09-06 | +2599% | 2014-08-29 | 29% | 2012-12-31 | 71% | yes | -21% |
| LITE | 2023-11-27 | 2026-10-06 | +2535% | 2026-09-30 | 1% | 2024-07-31 | 82% | yes | -26% |
| SRT3.DE | 2014-08-20 | 2021-09-08 | +2500% | 2016-02-29 | 40% | 2015-06-30 | 57% | yes | -24% |
| BE | 2023-12-11 | 2026-06-22 | +2460% | 2025-10-31 | 7% | 2025-10-31 | 7% | yes | -40% |
| BAMI.MI | 2020-03-12 | 2026-08-06 | +2370% | – |  | 2021-05-31 | 31% | yes | -23% |
| ARGX.BR | 2016-12-22 | 2021-02-11 | +2362% | – |  | 2020-07-31 | 3% | no | -27% |
| RHM.DE | 2021-04-06 | 2025-09-24 | +2288% | 2025-05-30 | 0% | 2022-03-31 | 46% | yes | -16% |
| FTAI | 2022-06-13 | 2026-02-26 | +2252% | 2023-07-31 | 40% | 2023-01-31 | 61% | yes | -19% |
| CRS | 2022-07-01 | 2026-07-06 | +2249% | – |  | 2023-01-31 | 54% | yes | -37% |
| ATI | 2020-03-12 | 2026-08-17 | +2218% | – |  | 2020-12-31 | 58% | yes | -29% |
| HWM | 2020-03-16 | 2026-08-18 | +2121% | 2024-02-29 | 16% | 2021-02-26 | 45% | yes | -16% |
| RR.L | 2022-07-05 | 2026-08-17 | +2111% | 2024-02-29 | 17% | 2023-02-28 | 53% | yes | -22% |
| PLTR | 2022-08-11 | 2025-11-03 | +2099% | 2023-05-31 | 62% | 2023-05-31 | 62% | yes | -29% |

## 7. Daily cadence — buy the day the confirmation prints (vs acting at month-ends)

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.


**Universe: core list + fintech add-on** (financials-lane names in the pooled growth top 5% with quality above the bottom quarter join the list; exclusions kept).

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +23.5% | -37.5% | 2026-11-20 | 1.20 | 1617 | 39% | +7.5% | -2.3% | 6% | 0% | 61 / 100 | 29.6 | 50 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +23.1% | -34.6% | 2026-11-20 | 1.22 | 1617 | 39% | +7.5% | -2.3% | 6% | 0% | 61 / 100 | 29.6 | 50 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.0% | -28.8% | 2018-12-24 | 1.26 | 1436 | 40% | +8.0% | -2.0% | 7% | 0% | 77 / 108 | 28.4 | 50 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.0% | -29.8% | 2026-11-20 | 1.27 | 993 | 44% | +11.7% | -2.2% | 10% | 1% | 108 / 149 | 27.0 | 50 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +24.6% | -28.3% | 2023-03-13 | 1.30 | 993 | 44% | +11.7% | -2.2% | 10% | 1% | 108 / 149 | 27.0 | 50 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -28.4% | 2023-03-13 | 1.27 | 904 | 44% | +10.2% | -2.2% | 9% | 0% | 110 / 150 | 24.7 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +25.6% | -27.7% | 2018-12-24 | 1.28 | 830 | 49% | +14.4% | -0.4% | 11% | 1% | 132 / 178 | 27.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +25.2% | -26.9% | 2023-02-24 | 1.32 | 830 | 49% | +14.4% | -0.4% | 11% | 1% | 132 / 178 | 27.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +25.2% | -27.4% | 2023-03-13 | 1.32 | 830 | 50% | +14.2% | -0.0% | 12% | 1% | 132 / 178 | 27.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.7% | -27.2% | 2018-12-24 | 1.26 | 790 | 48% | +12.1% | -0.9% | 11% | 1% | 127 / 171 | 24.6 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +24.8% | -27.7% | 2018-12-24 | 1.35 | 992 | 48% | +13.7% | -0.8% | 11% | 1% | 132 / 180 | 32.6 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +24.7% | -28.0% | 2018-12-24 | 1.36 | 1025 | 48% | +13.9% | -0.6% | 11% | 1% | 135 / 182 | 34.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +23.6% | -24.7% | 2023-03-13 | 1.31 | 795 | 51% | +27.3% | +0.4% | 15% | 4% | 192 / 327 | 47.6 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +24.6% | -26.7% | 2023-03-13 | 1.32 | 762 | 50% | +23.4% | +0.2% | 15% | 3% | 170 / 286 | 39.8 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +26.3% | -28.1% | 2018-12-24 | 1.33 | 820 | 49% | +16.3% | -0.2% | 12% | 2% | 148 / 200 | 30.0 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +25.7% | -29.2% | 2018-12-24 | 1.33 | 825 | 49% | +16.3% | -0.3% | 13% | 2% | 146 / 196 | 29.6 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +26.1% | -28.1% | 2023-03-13 | 1.34 | 835 | 49% | +17.0% | -0.3% | 12% | 2% | 147 / 195 | 29.8 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.7% | -27.3% | 2018-12-24 | 1.32 | 830 | 49% | +14.4% | -0.4% | 11% | 1% | 132 / 178 | 27.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.1% | -30.5% | 2019-03-04 | 1.23 | 830 | 49% | +14.4% | -0.4% | 11% | 1% | 132 / 178 | 27.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +24.1% | -31.5% | 2022-06-13 | 1.32 | 830 | 49% | +14.4% | -0.4% | 11% | 1% | 132 / 178 | 27.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +27.5% | -37.5% | 2022-06-13 | 1.26 | 830 | 49% | +14.4% | -0.4% | 11% | 1% | 132 / 178 | 27.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +21.5% | -26.9% | 2018-12-24 | 1.24 | 855 | 50% | +10.0% | +0.0% | 9% | 1% | 110 / 155 | 24.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +24.0% | -26.7% | 2018-12-24 | 1.31 | 842 | 48% | +13.0% | -0.4% | 11% | 1% | 126 / 171 | 26.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +25.2% | -29.2% | 2023-02-24 | 1.31 | 691 | 46% | +13.7% | -1.9% | 11% | 1% | 119 / 169 | 21.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +24.2% | -26.9% | 2023-02-24 | 1.31 | 808 | 49% | +14.0% | -0.3% | 11% | 1% | 132 / 179 | 26.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +24.8% | -28.5% | 2023-02-24 | 1.32 | 736 | 48% | +14.4% | -0.6% | 11% | 1% | 132 / 179 | 24.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +24.3% | -30.1% | 2023-02-24 | 1.31 | 663 | 48% | +14.4% | -0.8% | 12% | 1% | 131 / 178 | 21.6 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +21.6% | -30.3% | 2023-10-27 | 1.19 | 581 | 48% | +13.0% | -0.6% | 10% | 1% | 130 / 175 | 18.6 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +28.9% | -26.9% | 2018-12-24 | 1.47 | 1044 | 49% | +16.3% | -0.2% | 12% | 1% | 127 / 170 | 32.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +28.8% | -27.0% | 2018-12-24 | 1.46 | 1044 | 50% | +15.8% | +0.2% | 12% | 1% | 127 / 170 | 32.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +20.5% | -23.6% | 2023-02-24 | 1.23 | 830 | 49% | +14.4% | -0.4% | 11% | 1% | 132 / 178 | 27.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +22.2% | -25.0% | 2023-02-10 | 1.28 | 830 | 49% | +14.4% | -0.4% | 11% | 1% | 132 / 178 | 27.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +20.8% | -29.1% | 2022-08-26 | 1.23 | 830 | 49% | +14.4% | -0.4% | 11% | 1% | 132 / 178 | 27.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +22.1% | -22.1% | 2023-02-24 | 1.27 | 830 | 49% | +14.4% | -0.4% | 11% | 1% | 132 / 178 | 27.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +30.8% | -29.8% | 2023-02-24 | 1.37 | 830 | 49% | +14.4% | -0.4% | 11% | 1% | 132 / 178 | 27.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +26.8% | -29.1% | 2023-02-24 | 1.32 | 830 | 49% | +14.4% | -0.4% | 11% | 1% | 132 / 178 | 27.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +26.4% | -28.4% | 2023-02-24 | 1.32 | 830 | 49% | +14.4% | -0.4% | 11% | 1% | 132 / 178 | 27.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +24.9% | -26.7% | 2018-12-24 | 1.32 | 944 | 47% | +14.3% | -1.0% | 11% | 1% | 123 / 167 | 28.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +26.1% | -27.4% | 2020-04-03 | 1.35 | 944 | 47% | +14.3% | -1.0% | 11% | 1% | 123 / 167 | 28.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +29.4% | -30.2% | 2020-04-03 | 1.42 | 944 | 47% | +14.3% | -1.0% | 11% | 1% | 123 / 167 | 28.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +27.2% | -28.6% | 2020-04-03 | 1.38 | 944 | 47% | +14.3% | -1.0% | 11% | 1% | 123 / 167 | 28.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +30.5% | -31.5% | 2020-04-03 | 1.44 | 944 | 47% | +14.3% | -1.0% | 11% | 1% | 123 / 167 | 28.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +30.5% | -31.7% | 2020-04-03 | 1.44 | 944 | 47% | +14.3% | -1.0% | 11% | 1% | 123 / 167 | 28.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +26.3% | -27.6% | 2020-04-03 | 1.35 | 970 | 49% | +14.0% | -0.4% | 11% | 1% | 112 / 159 | 27.8 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +29.3% | -30.4% | 2020-04-03 | 1.42 | 970 | 49% | +14.0% | -0.4% | 11% | 1% | 112 / 159 | 27.8 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +30.1% | -31.7% | 2020-04-03 | 1.43 | 970 | 49% | +14.0% | -0.4% | 11% | 1% | 112 / 159 | 27.8 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +30.3% | -31.9% | 2020-04-03 | 1.44 | 970 | 49% | +14.0% | -0.4% | 11% | 1% | 112 / 159 | 27.8 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +25.1% | -29.9% | 2023-03-13 | 1.28 | 853 | 47% | +14.0% | -1.1% | 11% | 1% | 134 / 180 | 27.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +30.7% | -29.9% | 2023-03-13 | 1.41 | 853 | 47% | +14.0% | -1.1% | 11% | 1% | 134 / 180 | 27.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +30.8% | -26.9% | 2023-02-24 | 1.44 | 830 | 49% | +14.4% | -0.4% | 11% | 1% | 132 / 178 | 27.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +25.2% | -29.8% | 2023-02-24 | 1.24 | 830 | 49% | +14.4% | -0.4% | 11% | 1% | 132 / 178 | 27.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +26.8% | -31.0% | 2023-10-27 | 1.29 | 830 | 49% | +14.4% | -0.4% | 11% | 1% | 132 / 178 | 27.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +24.9% | -29.8% | 2023-02-24 | 1.30 | 830 | 49% | +14.4% | -0.4% | 11% | 1% | 132 / 178 | 27.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +25.2% | -29.8% | 2023-02-24 | 1.24 | 830 | 49% | +14.4% | -0.4% | 11% | 1% | 132 / 178 | 27.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +26.7% | -29.8% | 2023-02-24 | 1.29 | 830 | 49% | +14.4% | -0.4% | 11% | 1% | 132 / 178 | 27.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +25.4% | -29.0% | 2023-10-27 | 1.27 | 830 | 49% | +14.4% | -0.4% | 11% | 1% | 132 / 178 | 27.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +30.9% | -29.0% | 2023-10-27 | 1.40 | 830 | 49% | +14.4% | -0.4% | 11% | 1% | 132 / 178 | 27.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +32.5% | -30.7% | 2023-10-27 | 1.44 | 830 | 49% | +14.4% | -0.4% | 11% | 1% | 132 / 178 | 27.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +30.7% | -27.2% | 2023-03-13 | 1.44 | 830 | 49% | +14.4% | -0.4% | 11% | 1% | 132 / 178 | 27.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +30.9% | -29.0% | 2023-10-27 | 1.40 | 830 | 49% | +14.4% | -0.4% | 11% | 1% | 132 / 178 | 27.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +32.4% | -29.0% | 2023-10-27 | 1.44 | 830 | 49% | +14.4% | -0.4% | 11% | 1% | 132 / 178 | 27.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +29.1% | -29.0% | 2023-10-27 | 1.38 | 830 | 49% | +14.4% | -0.4% | 11% | 1% | 132 / 178 | 27.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +30.5% | -29.0% | 2023-10-27 | 1.40 | 830 | 49% | +14.4% | -0.4% | 11% | 1% | 132 / 178 | 27.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +31.4% | -29.0% | 2023-10-27 | 1.42 | 830 | 49% | +14.4% | -0.4% | 11% | 1% | 132 / 178 | 27.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +31.9% | -29.0% | 2023-10-27 | 1.44 | 830 | 49% | +14.4% | -0.4% | 11% | 1% | 132 / 178 | 27.1 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm, 2x in V windows | +34.8% | -26.9% | 2018-12-24 | 1.58 | 1044 | 49% | +16.3% | -0.2% | 12% | 1% | 127 / 170 | 32.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +36.4% | -28.9% | 2023-10-27 | 1.58 | 1044 | 49% | +16.3% | -0.2% | 12% | 1% | 127 / 170 | 32.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed [executed one close later] | +35.5% | -30.1% | 2023-10-27 | 1.55 | 1044 | 50% | +15.8% | +0.2% | 12% | 1% | 127 / 170 | 32.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm, 2x in V windows | +35.3% | -26.9% | 2018-12-24 | 1.58 | 1037 | 49% | +17.9% | -0.2% | 13% | 1% | 130 / 175 | 33.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +37.0% | -29.0% | 2023-10-27 | 1.58 | 1037 | 49% | +17.9% | -0.2% | 13% | 1% | 130 / 175 | 33.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm, 2x in V windows | +35.2% | -28.3% | 2018-12-24 | 1.57 | 1010 | 49% | +18.2% | -0.2% | 13% | 1% | 137 / 183 | 33.8 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +36.8% | -29.0% | 2023-10-27 | 1.56 | 1010 | 49% | +18.2% | -0.2% | 13% | 1% | 137 / 183 | 33.8 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm, 2x in V windows | +33.8% | -29.1% | 2026-11-20 | 1.51 | 1044 | 49% | +17.5% | -0.6% | 13% | 1% | 133 / 180 | 34.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +35.5% | -29.1% | 2026-11-20 | 1.51 | 1044 | 49% | +17.5% | -0.6% | 13% | 1% | 133 / 180 | 34.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +32.9% | -28.9% | 2023-10-27 | 1.52 | 1044 | 49% | +16.3% | -0.2% | 12% | 1% | 127 / 170 | 32.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book [executed one close later] | +32.3% | -30.1% | 2023-10-27 | 1.50 | 1044 | 50% | +15.8% | +0.2% | 12% | 1% | 127 / 170 | 32.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +34.3% | -28.9% | 2023-10-27 | 1.54 | 1044 | 49% | +16.3% | -0.2% | 12% | 1% | 127 / 170 | 32.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book [executed one close later] | +33.7% | -30.1% | 2023-10-27 | 1.52 | 1044 | 50% | +15.8% | +0.2% | 12% | 1% | 127 / 170 | 32.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +35.3% | -28.9% | 2023-10-27 | 1.56 | 1044 | 49% | +16.3% | -0.2% | 12% | 1% | 127 / 170 | 32.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book [executed one close later] | +34.7% | -30.1% | 2023-10-27 | 1.54 | 1044 | 50% | +15.8% | +0.2% | 12% | 1% | 127 / 170 | 32.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +35.9% | -28.9% | 2023-10-27 | 1.57 | 1044 | 49% | +16.3% | -0.2% | 12% | 1% | 127 / 170 | 32.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +35.3% | -30.1% | 2023-10-27 | 1.56 | 1044 | 50% | +15.8% | +0.2% | 12% | 1% | 127 / 170 | 32.4 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +25.2% | -30.7% | 2026-11-20 | 1.26 | 940 | 49% | +14.7% | -0.2% | 11% | 1% | 141 / 182 | 31.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +24.5% | -28.3% | 2018-12-24 | 1.29 | 940 | 49% | +14.7% | -0.2% | 11% | 1% | 141 / 182 | 31.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +23.9% | -28.2% | 2023-03-13 | 1.29 | 946 | 48% | +12.9% | -0.6% | 10% | 1% | 128 / 171 | 29.5 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +26.4% | -37.4% | 2022-06-13 | 1.23 | 940 | 49% | +14.7% | -0.2% | 11% | 1% | 141 / 182 | 31.2 | 50 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +31.2% | -28.4% | 2023-03-15 | 1.40 | 940 | 49% | +14.7% | -0.2% | 11% | 1% | 141 / 182 | 31.2 | 50 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.9% | -34.2% | 2026-12-15 | 1.17 | 741 | 47% | +12.3% | -1.5% | 9% | 1% | 126 / 165 | 22.3 | 50 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.4% | -30.1% | 2023-03-13 | 1.20 | 741 | 47% | +12.3% | -1.5% | 9% | 1% | 126 / 165 | 22.3 | 50 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.8% | -31.2% | 2019-01-14 | 1.20 | 698 | 48% | +11.6% | -0.9% | 9% | 1% | 124 / 163 | 20.8 | 50 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +26.3% | -28.5% | 2023-03-13 | 1.28 | 819 | 51% | +17.6% | +0.7% | 12% | 1% | 153 / 203 | 30.4 | 50 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +25.7% | -27.5% | 2023-03-13 | 1.31 | 819 | 51% | +17.6% | +0.7% | 12% | 1% | 153 / 203 | 30.4 | 50 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +24.6% | -30.2% | 2023-03-13 | 1.25 | 832 | 50% | +15.8% | +0.3% | 11% | 1% | 151 / 189 | 28.7 | 50 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +22.7% | -27.2% | 2018-12-24 | 1.28 | 819 | 51% | +17.6% | +0.7% | 12% | 1% | 153 / 203 | 30.4 | 50 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.5% | -29.3% | 2019-02-13 | 1.16 | 819 | 51% | +17.6% | +0.7% | 12% | 1% | 153 / 203 | 30.4 | 50 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +23.8% | -29.8% | 2022-06-13 | 1.28 | 819 | 51% | +17.6% | +0.7% | 12% | 1% | 153 / 203 | 30.4 | 50 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +27.5% | -35.2% | 2022-06-13 | 1.24 | 819 | 51% | +17.6% | +0.7% | 12% | 1% | 153 / 203 | 30.4 | 50 |
| G15.U100.G67 | daily | Caution/Exit | drift | storm | +25.6% | -33.9% | 2026-11-20 | 1.24 | 1506 | 38% | +7.6% | -2.6% | 7% | 0% | 54 / 96 | 26.4 | 47 |
| G15.U100.G67 | daily | Caution/Exit | monthly EW | storm | +25.0% | -31.1% | 2026-11-20 | 1.26 | 1506 | 38% | +7.6% | -2.6% | 7% | 0% | 54 / 96 | 26.4 | 47 |
| G15.U100.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.6% | -28.1% | 2023-03-13 | 1.26 | 1334 | 39% | +8.1% | -2.3% | 7% | 0% | 70 / 103 | 25.2 | 47 |
| G15.U100.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.3% | -29.1% | 2026-11-20 | 1.26 | 888 | 45% | +12.4% | -1.9% | 11% | 1% | 108 / 149 | 24.1 | 47 |
| G15.U100.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.4% | -27.2% | 2023-03-13 | 1.32 | 888 | 45% | +12.4% | -1.9% | 11% | 1% | 108 / 149 | 24.1 | 47 |
| G15.U100.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.3% | -26.7% | 2023-03-13 | 1.29 | 802 | 45% | +11.1% | -2.1% | 10% | 0% | 108 / 149 | 21.8 | 47 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.1% | -25.7% | 2023-03-13 | 1.31 | 733 | 50% | +16.1% | -0.2% | 13% | 2% | 134 / 180 | 24.1 | 47 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.9% | -25.0% | 2023-03-13 | 1.37 | 733 | 50% | +16.1% | -0.2% | 13% | 2% | 134 / 180 | 24.1 | 47 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +27.9% | -25.4% | 2023-02-24 | 1.37 | 733 | 51% | +16.0% | +1.0% | 13% | 2% | 134 / 180 | 24.1 | 47 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.9% | -24.8% | 2023-03-13 | 1.30 | 696 | 48% | +13.0% | -1.0% | 12% | 0% | 128 / 170 | 21.6 | 47 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.8% | -25.2% | 2018-12-24 | 1.35 | 733 | 50% | +16.1% | -0.2% | 13% | 2% | 134 / 180 | 24.1 | 47 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.4% | -29.6% | 2019-02-13 | 1.24 | 733 | 50% | +16.1% | -0.2% | 13% | 2% | 134 / 180 | 24.1 | 47 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +26.0% | -28.5% | 2022-03-08 | 1.36 | 733 | 50% | +16.1% | -0.2% | 13% | 2% | 134 / 180 | 24.1 | 47 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +29.7% | -35.2% | 2022-06-13 | 1.31 | 733 | 50% | +16.1% | -0.2% | 13% | 2% | 134 / 180 | 24.1 | 47 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.7% | -23.7% | 2023-02-24 | 1.48 | 939 | 50% | +18.0% | +0.1% | 13% | 1% | 127 / 170 | 29.3 | 47 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.7% | -24.6% | 2025-04-07 | 1.47 | 939 | 51% | +17.5% | +0.8% | 13% | 1% | 127 / 170 | 29.3 | 47 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +38.1% | -31.1% | 2023-10-27 | 1.56 | 939 | 50% | +18.0% | +0.1% | 13% | 1% | 127 / 170 | 29.3 | 47 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +36.9% | -32.6% | 2023-10-27 | 1.53 | 939 | 51% | +17.5% | +0.8% | 13% | 1% | 127 / 170 | 29.3 | 47 |
| G15.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +26.9% | -28.2% | 2026-11-20 | 1.27 | 843 | 50% | +15.9% | -0.1% | 12% | 2% | 135 / 181 | 27.8 | 47 |
| G15.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.4% | -25.9% | 2023-03-13 | 1.32 | 843 | 50% | +15.9% | -0.1% | 12% | 2% | 135 / 181 | 27.8 | 47 |
| G15.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.4% | -26.6% | 2023-03-13 | 1.29 | 856 | 48% | +13.3% | -0.9% | 11% | 0% | 126 / 166 | 26.0 | 47 |
| G15.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.6% | -30.4% | 2026-12-15 | 1.21 | 679 | 48% | +13.1% | -0.7% | 10% | 1% | 126 / 163 | 20.2 | 47 |
| G15.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.9% | -28.2% | 2023-03-13 | 1.24 | 679 | 48% | +13.1% | -0.7% | 10% | 1% | 126 / 163 | 20.2 | 47 |
| G15.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.1% | -26.9% | 2023-03-13 | 1.26 | 633 | 49% | +12.0% | -0.5% | 10% | 1% | 119 / 161 | 18.6 | 47 |
| G15.U100.G67 | month-end | Caution/Exit | drift | storm | +27.8% | -27.4% | 2023-03-13 | 1.28 | 747 | 52% | +18.6% | +1.0% | 13% | 1% | 153 / 200 | 27.2 | 47 |
| G15.U100.G67 | month-end | Caution/Exit | monthly EW | storm | +27.2% | -26.2% | 2023-03-13 | 1.32 | 747 | 52% | +18.6% | +1.0% | 13% | 1% | 153 / 200 | 27.2 | 47 |
| G15.U100.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.1% | -28.8% | 2023-03-13 | 1.29 | 758 | 51% | +16.4% | +0.6% | 12% | 1% | 150 / 183 | 25.3 | 47 |
| G15.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.0% | -27.8% | 2018-12-24 | 1.29 | 747 | 52% | +18.6% | +1.0% | 13% | 1% | 153 / 200 | 27.2 | 47 |
| G15.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.5% | -32.0% | 2019-02-13 | 1.17 | 747 | 52% | +18.6% | +1.0% | 13% | 1% | 153 / 200 | 27.2 | 47 |
| G15.U100.G67 | month-end | Caution/Exit | monthly EW | trend half | +25.2% | -29.1% | 2022-03-08 | 1.29 | 747 | 52% | +18.6% | +1.0% | 13% | 1% | 153 / 200 | 27.2 | 47 |
| G15.U100.G67 | month-end | Caution/Exit | monthly EW | none | +29.2% | -33.6% | 2022-06-13 | 1.27 | 747 | 52% | +18.6% | +1.0% | 13% | 1% | 153 / 200 | 27.2 | 47 |
| G10.Q75.G67 | daily | Caution/Exit | drift | storm | +24.7% | -36.1% | 2026-11-25 | 1.17 | 1190 | 37% | +7.5% | -2.6% | 7% | 0% | 58 / 98 | 21.3 | 34 |
| G10.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +24.2% | -33.2% | 2026-11-25 | 1.19 | 1190 | 37% | +7.5% | -2.6% | 7% | 0% | 58 / 98 | 21.3 | 34 |
| G10.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.1% | -30.4% | 2026-11-25 | 1.22 | 1049 | 39% | +8.0% | -2.2% | 7% | 0% | 77 / 106 | 20.3 | 34 |
| G10.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.4% | -32.4% | 2023-02-22 | 1.30 | 702 | 44% | +12.9% | -2.0% | 11% | 1% | 99 / 144 | 18.5 | 34 |
| G10.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.8% | -31.6% | 2023-02-24 | 1.33 | 702 | 44% | +12.9% | -2.0% | 11% | 1% | 99 / 144 | 18.5 | 34 |
| G10.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.8% | -31.4% | 2023-02-24 | 1.29 | 636 | 44% | +10.6% | -2.8% | 10% | 0% | 99 / 144 | 16.7 | 34 |
| G10.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.2% | -30.0% | 2023-02-24 | 1.29 | 585 | 48% | +15.7% | -0.8% | 12% | 2% | 128 / 174 | 18.6 | 34 |
| G10.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.7% | -29.1% | 2023-02-24 | 1.33 | 585 | 48% | +15.7% | -0.8% | 12% | 2% | 128 / 174 | 18.6 | 34 |
| G10.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +27.3% | -30.1% | 2023-02-24 | 1.31 | 585 | 48% | +15.6% | -1.4% | 12% | 2% | 128 / 174 | 18.6 | 34 |
| G10.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.3% | -29.2% | 2023-02-24 | 1.29 | 552 | 46% | +12.7% | -1.9% | 11% | 1% | 123 / 164 | 16.6 | 34 |
| G10.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.9% | -29.1% | 2023-02-24 | 1.32 | 585 | 48% | +15.7% | -0.8% | 12% | 2% | 128 / 174 | 18.6 | 34 |
| G10.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.9% | -32.7% | 2019-03-04 | 1.23 | 585 | 48% | +15.7% | -0.8% | 12% | 2% | 128 / 174 | 18.6 | 34 |
| G10.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +26.8% | -31.1% | 2022-02-22 | 1.35 | 585 | 48% | +15.7% | -0.8% | 12% | 2% | 128 / 174 | 18.6 | 34 |
| G10.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +31.0% | -35.7% | 2020-03-23 | 1.32 | 585 | 48% | +15.7% | -0.8% | 12% | 2% | 128 / 174 | 18.6 | 34 |
| G10.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +32.7% | -26.6% | 2018-12-24 | 1.52 | 798 | 50% | +18.5% | -0.1% | 13% | 1% | 125 / 168 | 24.5 | 34 |
| G10.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +32.5% | -28.2% | 2018-12-24 | 1.51 | 798 | 50% | +17.9% | -0.2% | 14% | 1% | 125 / 168 | 24.5 | 34 |
| G10.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.7% | -30.0% | 2023-10-26 | 1.60 | 798 | 50% | +18.5% | -0.1% | 13% | 1% | 125 / 168 | 24.5 | 34 |
| G10.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +38.9% | -31.0% | 2023-10-26 | 1.58 | 798 | 50% | +17.9% | -0.2% | 14% | 1% | 125 / 168 | 24.5 | 34 |
| G10.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.4% | -29.0% | 2018-12-24 | 1.26 | 700 | 47% | +15.2% | -1.2% | 12% | 2% | 133 / 177 | 22.6 | 34 |
| G10.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.8% | -28.3% | 2018-12-24 | 1.30 | 700 | 47% | +15.2% | -1.2% | 12% | 2% | 133 / 177 | 22.6 | 34 |
| G10.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.4% | -28.5% | 2023-03-13 | 1.29 | 702 | 46% | +13.1% | -1.4% | 11% | 1% | 124 / 165 | 21.1 | 34 |
| G10.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.4% | -31.2% | 2026-11-23 | 1.12 | 555 | 47% | +12.7% | -1.4% | 10% | 1% | 120 / 162 | 16.5 | 34 |
| G10.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.2% | -30.4% | 2023-02-24 | 1.15 | 555 | 47% | +12.7% | -1.4% | 10% | 1% | 120 / 162 | 16.5 | 34 |
| G10.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.1% | -29.9% | 2023-03-13 | 1.13 | 522 | 48% | +11.7% | -0.8% | 10% | 1% | 124 / 161 | 15.5 | 34 |
| G10.Q75.G67 | month-end | Caution/Exit | drift | storm | +28.3% | -29.7% | 2023-03-13 | 1.29 | 604 | 50% | +18.7% | +0.3% | 12% | 1% | 153 / 200 | 22.0 | 34 |
| G10.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +27.5% | -28.5% | 2023-03-13 | 1.32 | 604 | 50% | +18.7% | +0.3% | 12% | 1% | 153 / 200 | 22.0 | 34 |
| G10.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.1% | -31.8% | 2023-03-13 | 1.26 | 614 | 50% | +16.4% | +0.0% | 12% | 1% | 150 / 185 | 20.7 | 34 |
| G10.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.2% | -27.3% | 2023-03-13 | 1.29 | 604 | 50% | +18.7% | +0.3% | 12% | 1% | 153 / 200 | 22.0 | 34 |
| G10.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.8% | -30.5% | 2019-02-13 | 1.17 | 604 | 50% | +18.7% | +0.3% | 12% | 1% | 153 / 200 | 22.0 | 34 |
| G10.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +25.4% | -31.0% | 2022-06-13 | 1.29 | 604 | 50% | +18.7% | +0.3% | 12% | 1% | 153 / 200 | 22.0 | 34 |
| G10.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +29.6% | -34.3% | 2022-06-13 | 1.27 | 604 | 50% | +18.7% | +0.3% | 12% | 1% | 153 / 200 | 22.0 | 34 |
| G10.U100.G67 | daily | Caution/Exit | drift | storm | +27.4% | -33.3% | 2026-11-25 | 1.24 | 1079 | 37% | +8.0% | -2.7% | 7% | 0% | 53 / 96 | 18.8 | 32 |
| G10.U100.G67 | daily | Caution/Exit | monthly EW | storm | +27.0% | -30.6% | 2023-03-13 | 1.26 | 1079 | 37% | +8.0% | -2.7% | 7% | 0% | 53 / 96 | 18.8 | 32 |
| G10.U100.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.6% | -31.2% | 2023-03-13 | 1.26 | 942 | 39% | +8.5% | -2.4% | 7% | 0% | 70 / 104 | 17.8 | 32 |
| G10.U100.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.6% | -30.8% | 2023-03-13 | 1.32 | 628 | 45% | +13.5% | -1.9% | 12% | 1% | 103 / 148 | 17.0 | 32 |
| G10.U100.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +29.8% | -30.2% | 2023-03-13 | 1.37 | 628 | 45% | +13.5% | -1.9% | 12% | 1% | 103 / 148 | 17.0 | 32 |
| G10.U100.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.3% | -30.3% | 2023-03-13 | 1.29 | 561 | 44% | +11.3% | -3.0% | 11% | 0% | 105 / 148 | 15.1 | 32 |
| G10.U100.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +31.2% | -28.6% | 2023-02-24 | 1.35 | 521 | 51% | +18.0% | +0.4% | 14% | 2% | 134 / 180 | 17.2 | 32 |
| G10.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +31.0% | -27.9% | 2023-02-24 | 1.40 | 521 | 51% | +18.0% | +0.4% | 14% | 2% | 134 / 180 | 17.2 | 32 |
| G10.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +30.9% | -29.3% | 2023-03-13 | 1.40 | 521 | 51% | +17.9% | +1.5% | 14% | 2% | 134 / 180 | 17.2 | 32 |
| G10.U100.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +28.1% | -28.8% | 2023-02-24 | 1.29 | 489 | 47% | +13.4% | -1.2% | 13% | 1% | 128 / 168 | 15.0 | 32 |
| G10.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +27.7% | -27.9% | 2023-02-24 | 1.39 | 521 | 51% | +18.0% | +0.4% | 14% | 2% | 134 / 180 | 17.2 | 32 |
| G10.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +24.2% | -32.7% | 2019-03-06 | 1.28 | 521 | 51% | +18.0% | +0.4% | 14% | 2% | 134 / 180 | 17.2 | 32 |
| G10.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +29.8% | -30.3% | 2022-02-23 | 1.43 | 521 | 51% | +18.0% | +0.4% | 14% | 2% | 134 / 180 | 17.2 | 32 |
| G10.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +34.6% | -33.2% | 2022-06-13 | 1.41 | 521 | 51% | +18.0% | +0.4% | 14% | 2% | 134 / 180 | 17.2 | 32 |
| G10.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +35.0% | -24.4% | 2023-02-24 | 1.56 | 739 | 53% | +20.3% | +1.3% | 14% | 1% | 129 / 170 | 23.0 | 32 |
| G10.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +35.0% | -25.7% | 2023-03-13 | 1.55 | 739 | 53% | +19.7% | +1.6% | 14% | 1% | 129 / 170 | 23.0 | 32 |
| G10.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +42.9% | -29.3% | 2023-10-26 | 1.64 | 739 | 53% | +20.3% | +1.3% | 14% | 1% | 129 / 170 | 23.0 | 32 |
| G10.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +41.6% | -30.9% | 2023-10-26 | 1.61 | 739 | 53% | +19.7% | +1.6% | 14% | 1% | 129 / 170 | 23.0 | 32 |
| G10.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +29.8% | -28.0% | 2023-03-13 | 1.32 | 609 | 50% | +17.5% | -0.2% | 13% | 2% | 139 / 182 | 20.3 | 32 |
| G10.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +29.3% | -26.9% | 2023-03-13 | 1.36 | 609 | 50% | +17.5% | -0.2% | 13% | 2% | 139 / 182 | 20.3 | 32 |
| G10.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +27.6% | -28.5% | 2023-03-13 | 1.31 | 617 | 47% | +14.2% | -1.2% | 12% | 0% | 126 / 167 | 18.8 | 32 |
| G10.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +28.1% | -29.3% | 2023-03-13 | 1.20 | 477 | 49% | +14.8% | -0.1% | 11% | 1% | 128 / 168 | 14.7 | 32 |
| G10.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +28.0% | -29.1% | 2023-03-13 | 1.23 | 477 | 49% | +14.8% | -0.1% | 11% | 1% | 128 / 168 | 14.7 | 32 |
| G10.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.9% | -28.2% | 2023-03-13 | 1.18 | 446 | 50% | +12.9% | -0.1% | 11% | 1% | 127 / 165 | 13.5 | 32 |
| G10.U100.G67 | month-end | Caution/Exit | drift | storm | +30.1% | -28.6% | 2023-03-13 | 1.32 | 534 | 51% | +20.4% | +0.7% | 13% | 1% | 153 / 202 | 19.7 | 32 |
| G10.U100.G67 | month-end | Caution/Exit | monthly EW | storm | +29.2% | -27.2% | 2023-03-13 | 1.35 | 534 | 51% | +20.4% | +0.7% | 13% | 1% | 153 / 202 | 19.7 | 32 |
| G10.U100.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.3% | -30.7% | 2023-03-13 | 1.29 | 546 | 49% | +17.1% | +0.0% | 13% | 1% | 150 / 182 | 18.2 | 32 |
| G10.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.8% | -26.8% | 2018-12-24 | 1.33 | 534 | 51% | +20.4% | +0.7% | 13% | 1% | 153 / 202 | 19.7 | 32 |
| G10.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.3% | -32.6% | 2019-03-06 | 1.21 | 534 | 51% | +20.4% | +0.7% | 13% | 1% | 153 / 202 | 19.7 | 32 |
| G10.U100.G67 | month-end | Caution/Exit | monthly EW | trend half | +27.7% | -30.9% | 2022-02-23 | 1.35 | 534 | 51% | +20.4% | +0.7% | 13% | 1% | 153 / 202 | 19.7 | 32 |
| G10.U100.G67 | month-end | Caution/Exit | monthly EW | none | +32.5% | -31.2% | 2022-02-23 | 1.34 | 534 | 51% | +20.4% | +0.7% | 13% | 1% | 153 / 202 | 19.7 | 32 |
| G9.Q75.G67 | daily | Caution/Exit | drift | storm | +24.9% | -36.3% | 2026-11-25 | 1.16 | 1115 | 37% | +7.6% | -2.6% | 7% | 0% | 61 / 98 | 20.0 | 31 |
| G9.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +24.3% | -33.9% | 2026-11-25 | 1.18 | 1115 | 37% | +7.6% | -2.6% | 7% | 0% | 61 / 98 | 20.0 | 31 |
| G9.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.6% | -30.6% | 2023-03-13 | 1.19 | 982 | 39% | +8.0% | -2.3% | 7% | 0% | 77 / 107 | 19.1 | 31 |
| G9.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.5% | -32.5% | 2023-03-13 | 1.29 | 658 | 44% | +12.8% | -2.4% | 11% | 1% | 100 / 143 | 17.2 | 31 |
| G9.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.8% | -31.7% | 2023-03-13 | 1.31 | 658 | 44% | +12.8% | -2.4% | 11% | 1% | 100 / 143 | 17.2 | 31 |
| G9.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.2% | -31.9% | 2023-03-13 | 1.25 | 595 | 43% | +10.7% | -2.9% | 10% | 0% | 99 / 143 | 15.5 | 31 |
| G9.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.9% | -29.9% | 2023-02-24 | 1.31 | 547 | 49% | +16.3% | -0.3% | 13% | 2% | 132 / 174 | 17.5 | 31 |
| G9.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.4% | -29.1% | 2023-02-24 | 1.35 | 547 | 49% | +16.3% | -0.3% | 13% | 2% | 132 / 174 | 17.5 | 31 |
| G9.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +28.1% | -29.5% | 2023-03-13 | 1.34 | 547 | 49% | +16.2% | -0.8% | 13% | 2% | 132 / 174 | 17.5 | 31 |
| G9.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.8% | -29.5% | 2023-02-24 | 1.23 | 514 | 47% | +12.8% | -1.7% | 12% | 1% | 123 / 164 | 15.4 | 31 |
| G9.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.4% | -29.1% | 2023-02-24 | 1.34 | 547 | 49% | +16.3% | -0.3% | 13% | 2% | 132 / 174 | 17.5 | 31 |
| G9.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +22.2% | -32.7% | 2019-03-04 | 1.23 | 547 | 49% | +16.3% | -0.3% | 13% | 2% | 132 / 174 | 17.5 | 31 |
| G9.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +27.5% | -31.1% | 2022-02-23 | 1.38 | 547 | 49% | +16.3% | -0.3% | 13% | 2% | 132 / 174 | 17.5 | 31 |
| G9.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +31.7% | -36.7% | 2020-03-23 | 1.34 | 547 | 49% | +16.3% | -0.3% | 13% | 2% | 132 / 174 | 17.5 | 31 |
| G9.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +33.3% | -26.6% | 2018-12-24 | 1.53 | 762 | 51% | +18.9% | +0.2% | 14% | 1% | 126 / 167 | 23.3 | 31 |
| G9.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +33.2% | -28.2% | 2018-12-24 | 1.53 | 762 | 50% | +18.3% | +0.1% | 14% | 1% | 126 / 167 | 23.3 | 31 |
| G9.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +40.0% | -32.0% | 2023-10-26 | 1.61 | 762 | 51% | +18.9% | +0.2% | 14% | 1% | 126 / 167 | 23.3 | 31 |
| G9.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +39.4% | -32.7% | 2023-10-26 | 1.59 | 762 | 50% | +18.3% | +0.1% | 14% | 1% | 126 / 167 | 23.3 | 31 |
| G9.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.7% | -29.1% | 2018-12-24 | 1.26 | 659 | 48% | +15.5% | -1.2% | 12% | 2% | 131 / 176 | 21.2 | 31 |
| G9.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.9% | -28.5% | 2018-12-24 | 1.29 | 659 | 48% | +15.5% | -1.2% | 12% | 2% | 131 / 176 | 21.2 | 31 |
| G9.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.7% | -28.6% | 2023-02-24 | 1.25 | 662 | 46% | +13.1% | -1.7% | 11% | 1% | 122 / 164 | 19.8 | 31 |
| G9.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.2% | -32.6% | 2023-10-30 | 1.10 | 515 | 47% | +12.9% | -1.0% | 10% | 1% | 120 / 161 | 15.3 | 31 |
| G9.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.1% | -31.9% | 2023-10-30 | 1.13 | 515 | 47% | +12.9% | -1.0% | 10% | 1% | 120 / 161 | 15.3 | 31 |
| G9.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.4% | -30.1% | 2023-10-26 | 1.09 | 487 | 48% | +11.7% | -0.9% | 10% | 1% | 119 / 159 | 14.2 | 31 |
| G9.Q75.G67 | month-end | Caution/Exit | drift | storm | +28.5% | -29.9% | 2023-03-13 | 1.28 | 567 | 50% | +19.2% | +0.2% | 13% | 2% | 153 / 199 | 20.8 | 31 |
| G9.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +27.4% | -28.6% | 2023-03-13 | 1.31 | 567 | 50% | +19.2% | +0.2% | 13% | 2% | 153 / 199 | 20.8 | 31 |
| G9.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +26.9% | -32.2% | 2023-03-13 | 1.24 | 577 | 49% | +16.6% | +0.0% | 12% | 1% | 124 / 183 | 19.5 | 31 |
| G9.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.1% | -28.2% | 2018-12-24 | 1.27 | 567 | 50% | +19.2% | +0.2% | 13% | 2% | 153 / 199 | 20.8 | 31 |
| G9.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.6% | -31.1% | 2019-02-13 | 1.15 | 567 | 50% | +19.2% | +0.2% | 13% | 2% | 153 / 199 | 20.8 | 31 |
| G9.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +24.6% | -35.8% | 2022-06-14 | 1.24 | 567 | 50% | +19.2% | +0.2% | 13% | 2% | 153 / 199 | 20.8 | 31 |
| G9.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +28.3% | -42.5% | 2022-06-14 | 1.21 | 567 | 50% | +19.2% | +0.2% | 13% | 2% | 153 / 199 | 20.8 | 31 |
| G9.U100.G67 | daily | Caution/Exit | drift | storm | +27.7% | -35.6% | 2026-11-25 | 1.24 | 1013 | 37% | +8.0% | -2.9% | 7% | 0% | 54 / 96 | 17.7 | 29 |
| G9.U100.G67 | daily | Caution/Exit | monthly EW | storm | +27.3% | -32.9% | 2026-11-25 | 1.26 | 1013 | 37% | +8.0% | -2.9% | 7% | 0% | 54 / 96 | 17.7 | 29 |
| G9.U100.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +27.1% | -30.1% | 2023-03-13 | 1.26 | 881 | 39% | +8.6% | -2.5% | 8% | 0% | 72 / 104 | 16.8 | 29 |
| G9.U100.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +30.1% | -29.5% | 2023-03-13 | 1.31 | 578 | 45% | +13.6% | -1.9% | 13% | 1% | 104 / 149 | 15.7 | 29 |
| G9.U100.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +30.4% | -28.9% | 2023-03-13 | 1.36 | 578 | 45% | +13.6% | -1.9% | 13% | 1% | 104 / 149 | 15.7 | 29 |
| G9.U100.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.4% | -29.0% | 2023-03-13 | 1.28 | 515 | 44% | +11.8% | -3.0% | 12% | 0% | 106 / 149 | 14.0 | 29 |
| G9.U100.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +31.9% | -28.3% | 2023-02-22 | 1.36 | 483 | 51% | +18.7% | +0.5% | 15% | 2% | 135 / 182 | 16.0 | 29 |
| G9.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +31.7% | -27.6% | 2023-02-24 | 1.42 | 483 | 51% | +18.7% | +0.5% | 15% | 2% | 135 / 182 | 16.0 | 29 |
| G9.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +31.9% | -29.1% | 2023-03-13 | 1.42 | 483 | 52% | +18.6% | +1.6% | 14% | 2% | 135 / 182 | 16.0 | 29 |
| G9.U100.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.6% | -29.0% | 2023-02-24 | 1.23 | 450 | 47% | +13.7% | -1.2% | 14% | 1% | 129 / 169 | 13.9 | 29 |
| G9.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +28.0% | -27.6% | 2023-02-24 | 1.39 | 483 | 51% | +18.7% | +0.5% | 15% | 2% | 135 / 182 | 16.0 | 29 |
| G9.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +24.2% | -32.6% | 2019-03-06 | 1.26 | 483 | 51% | +18.7% | +0.5% | 15% | 2% | 135 / 182 | 16.0 | 29 |
| G9.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +30.1% | -29.8% | 2022-02-23 | 1.43 | 483 | 51% | +18.7% | +0.5% | 15% | 2% | 135 / 182 | 16.0 | 29 |
| G9.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +35.3% | -32.7% | 2022-06-13 | 1.42 | 483 | 51% | +18.7% | +0.5% | 15% | 2% | 135 / 182 | 16.0 | 29 |
| G9.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +36.1% | -24.9% | 2023-02-24 | 1.58 | 700 | 52% | +20.8% | +1.3% | 15% | 1% | 130 / 170 | 21.8 | 29 |
| G9.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +36.3% | -26.3% | 2023-03-13 | 1.59 | 700 | 53% | +20.3% | +1.9% | 15% | 1% | 130 / 170 | 21.8 | 29 |
| G9.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +43.6% | -29.6% | 2023-10-26 | 1.66 | 700 | 52% | +20.8% | +1.3% | 15% | 1% | 130 / 170 | 21.8 | 29 |
| G9.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +42.8% | -31.2% | 2023-10-26 | 1.64 | 700 | 53% | +20.3% | +1.9% | 15% | 1% | 130 / 170 | 21.8 | 29 |
| G9.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +29.9% | -27.7% | 2023-03-13 | 1.31 | 576 | 49% | +17.8% | -0.3% | 14% | 2% | 134 / 182 | 19.2 | 29 |
| G9.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +29.3% | -26.9% | 2023-03-13 | 1.35 | 576 | 49% | +17.8% | -0.3% | 14% | 2% | 134 / 182 | 19.2 | 29 |
| G9.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +27.3% | -28.1% | 2023-02-24 | 1.28 | 583 | 47% | +14.3% | -1.7% | 13% | 1% | 123 / 166 | 17.7 | 29 |
| G9.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +28.5% | -28.9% | 2026-11-23 | 1.19 | 445 | 48% | +14.9% | -0.5% | 11% | 1% | 126 / 166 | 13.6 | 29 |
| G9.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +28.5% | -28.7% | 2023-03-13 | 1.23 | 445 | 48% | +14.9% | -0.5% | 11% | 1% | 126 / 166 | 13.6 | 29 |
| G9.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +27.1% | -27.9% | 2019-01-14 | 1.17 | 417 | 49% | +13.0% | -0.7% | 12% | 0% | 126 / 163 | 12.5 | 29 |
| G9.U100.G67 | month-end | Caution/Exit | drift | storm | +29.8% | -28.5% | 2023-03-13 | 1.29 | 506 | 50% | +20.3% | +0.0% | 14% | 1% | 153 / 200 | 18.6 | 29 |
| G9.U100.G67 | month-end | Caution/Exit | monthly EW | storm | +28.8% | -26.9% | 2023-03-13 | 1.32 | 506 | 50% | +20.3% | +0.0% | 14% | 1% | 153 / 200 | 18.6 | 29 |
| G9.U100.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.7% | -30.9% | 2023-03-13 | 1.26 | 516 | 48% | +17.0% | -0.5% | 13% | 1% | 123 / 180 | 17.1 | 29 |
| G9.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.4% | -26.8% | 2018-12-24 | 1.29 | 506 | 50% | +20.3% | +0.0% | 14% | 1% | 153 / 200 | 18.6 | 29 |
| G9.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.8% | -32.5% | 2019-02-13 | 1.17 | 506 | 50% | +20.3% | +0.0% | 14% | 1% | 153 / 200 | 18.6 | 29 |
| G9.U100.G67 | month-end | Caution/Exit | monthly EW | trend half | +26.1% | -36.0% | 2022-06-14 | 1.27 | 506 | 50% | +20.3% | +0.0% | 14% | 1% | 153 / 200 | 18.6 | 29 |
| G9.U100.G67 | month-end | Caution/Exit | monthly EW | none | +30.1% | -43.4% | 2022-06-14 | 1.24 | 506 | 50% | +20.3% | +0.0% | 14% | 1% | 153 / 200 | 18.6 | 29 |
| G8.Q75.G67 | daily | Caution/Exit | drift | storm | +24.0% | -38.6% | 2026-11-20 | 1.12 | 1039 | 37% | +7.4% | -2.7% | 7% | 0% | 58 / 96 | 18.7 | 28 |
| G8.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +23.6% | -36.1% | 2026-11-20 | 1.14 | 1039 | 37% | +7.4% | -2.7% | 7% | 0% | 58 / 96 | 18.7 | 28 |
| G8.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.7% | -33.4% | 2026-11-20 | 1.14 | 913 | 38% | +7.8% | -2.4% | 7% | 0% | 75 / 105 | 17.9 | 28 |
| G8.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.2% | -32.7% | 2023-03-13 | 1.29 | 594 | 43% | +13.0% | -2.8% | 11% | 1% | 99 / 142 | 15.9 | 28 |
| G8.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.5% | -31.7% | 2023-03-13 | 1.32 | 594 | 43% | +13.0% | -2.8% | 11% | 1% | 99 / 142 | 15.9 | 28 |
| G8.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.8% | -31.6% | 2023-03-13 | 1.26 | 534 | 43% | +10.8% | -3.6% | 10% | 0% | 99 / 142 | 14.3 | 28 |
| G8.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +29.2% | -30.3% | 2023-02-24 | 1.30 | 493 | 48% | +16.6% | -0.8% | 14% | 2% | 127 / 172 | 16.0 | 28 |
| G8.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.8% | -29.3% | 2023-02-24 | 1.35 | 493 | 48% | +16.6% | -0.8% | 14% | 2% | 127 / 172 | 16.0 | 28 |
| G8.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +28.2% | -30.2% | 2023-03-13 | 1.32 | 493 | 48% | +16.4% | -1.2% | 14% | 2% | 127 / 172 | 16.0 | 28 |
| G8.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.1% | -30.7% | 2023-02-24 | 1.22 | 459 | 46% | +12.7% | -2.2% | 12% | 1% | 121 / 162 | 14.1 | 28 |
| G8.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.8% | -29.3% | 2023-02-24 | 1.34 | 493 | 48% | +16.6% | -0.8% | 14% | 2% | 127 / 172 | 16.0 | 28 |
| G8.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +22.6% | -33.9% | 2019-03-04 | 1.23 | 493 | 48% | +16.6% | -0.8% | 14% | 2% | 127 / 172 | 16.0 | 28 |
| G8.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +26.7% | -34.8% | 2022-10-12 | 1.33 | 493 | 48% | +16.6% | -0.8% | 14% | 2% | 127 / 172 | 16.0 | 28 |
| G8.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +29.6% | -44.2% | 2022-10-12 | 1.28 | 493 | 48% | +16.6% | -0.8% | 14% | 2% | 127 / 172 | 16.0 | 28 |
| G8.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +33.3% | -26.4% | 2025-04-07 | 1.51 | 704 | 51% | +19.3% | +0.2% | 14% | 1% | 123 / 166 | 22.1 | 28 |
| G8.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +32.9% | -27.8% | 2025-04-07 | 1.50 | 704 | 50% | +18.7% | +0.1% | 14% | 1% | 123 / 166 | 22.1 | 28 |
| G8.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +40.0% | -31.6% | 2023-10-26 | 1.59 | 704 | 51% | +19.3% | +0.2% | 14% | 1% | 123 / 166 | 22.1 | 28 |
| G8.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +38.9% | -32.1% | 2023-10-26 | 1.56 | 704 | 50% | +18.7% | +0.1% | 14% | 1% | 123 / 166 | 22.1 | 28 |
| G8.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.5% | -30.8% | 2026-11-20 | 1.24 | 607 | 46% | +15.7% | -1.9% | 13% | 2% | 127 / 174 | 19.6 | 28 |
| G8.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.7% | -29.3% | 2023-03-13 | 1.27 | 607 | 46% | +15.7% | -1.9% | 13% | 2% | 127 / 174 | 19.6 | 28 |
| G8.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.1% | -29.8% | 2023-03-13 | 1.21 | 607 | 45% | +13.0% | -2.1% | 12% | 1% | 119 / 163 | 18.3 | 28 |
| G8.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.6% | -34.4% | 2023-10-26 | 1.09 | 468 | 45% | +13.3% | -2.8% | 11% | 1% | 118 / 161 | 14.2 | 28 |
| G8.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.5% | -33.7% | 2023-10-26 | 1.12 | 468 | 45% | +13.3% | -2.8% | 11% | 1% | 118 / 161 | 14.2 | 28 |
| G8.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.8% | -31.7% | 2023-03-13 | 1.07 | 441 | 46% | +12.2% | -2.3% | 11% | 1% | 118 / 159 | 13.2 | 28 |
| G8.Q75.G67 | month-end | Caution/Exit | drift | storm | +29.0% | -30.4% | 2023-03-13 | 1.29 | 525 | 49% | +19.4% | -0.2% | 13% | 2% | 152 / 197 | 19.1 | 28 |
| G8.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +28.0% | -29.0% | 2023-03-13 | 1.31 | 525 | 49% | +19.4% | -0.2% | 13% | 2% | 152 / 197 | 19.1 | 28 |
| G8.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +26.8% | -32.9% | 2023-03-13 | 1.23 | 533 | 48% | +16.6% | -0.5% | 12% | 2% | 123 / 182 | 17.9 | 28 |
| G8.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.7% | -28.8% | 2018-12-24 | 1.28 | 525 | 49% | +19.4% | -0.2% | 13% | 2% | 152 / 197 | 19.1 | 28 |
| G8.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.1% | -31.9% | 2019-02-21 | 1.16 | 525 | 49% | +19.4% | -0.2% | 13% | 2% | 152 / 197 | 19.1 | 28 |
| G8.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +25.2% | -36.1% | 2022-06-14 | 1.25 | 525 | 49% | +19.4% | -0.2% | 13% | 2% | 152 / 197 | 19.1 | 28 |
| G8.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +28.9% | -43.1% | 2022-06-14 | 1.23 | 525 | 49% | +19.4% | -0.2% | 13% | 2% | 152 / 197 | 19.1 | 28 |
| G8.U100.G67 | daily | Caution/Exit | drift | storm | +27.2% | -36.8% | 2026-11-25 | 1.20 | 945 | 37% | +7.9% | -3.0% | 7% | 0% | 53 / 94 | 16.6 | 26 |
| G8.U100.G67 | daily | Caution/Exit | monthly EW | storm | +26.9% | -34.3% | 2026-11-25 | 1.23 | 945 | 37% | +7.9% | -3.0% | 7% | 0% | 53 / 94 | 16.6 | 26 |
| G8.U100.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -31.9% | 2023-03-13 | 1.19 | 821 | 38% | +8.4% | -2.6% | 7% | 0% | 70 / 102 | 15.7 | 26 |
| G8.U100.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.1% | -31.1% | 2023-03-13 | 1.26 | 527 | 44% | +13.4% | -2.2% | 13% | 1% | 102 / 147 | 14.6 | 26 |
| G8.U100.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +29.6% | -30.7% | 2023-03-13 | 1.31 | 527 | 44% | +13.4% | -2.2% | 13% | 1% | 102 / 147 | 14.6 | 26 |
| G8.U100.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.8% | -31.1% | 2020-04-09 | 1.20 | 466 | 42% | +11.7% | -3.9% | 12% | 0% | 102 / 147 | 12.9 | 26 |
| G8.U100.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +32.4% | -29.5% | 2023-02-24 | 1.37 | 440 | 51% | +18.7% | +0.6% | 15% | 2% | 134 / 180 | 15.0 | 26 |
| G8.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +32.3% | -29.0% | 2023-02-24 | 1.43 | 440 | 51% | +18.7% | +0.6% | 15% | 2% | 134 / 180 | 15.0 | 26 |
| G8.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +32.1% | -29.3% | 2023-03-13 | 1.42 | 440 | 52% | +18.8% | +1.8% | 14% | 2% | 134 / 180 | 15.0 | 26 |
| G8.U100.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.8% | -31.2% | 2023-02-24 | 1.23 | 405 | 47% | +13.7% | -1.7% | 14% | 1% | 126 / 168 | 12.8 | 26 |
| G8.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +28.5% | -29.0% | 2023-02-24 | 1.40 | 440 | 51% | +18.7% | +0.6% | 15% | 2% | 134 / 180 | 15.0 | 26 |
| G8.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +24.5% | -32.2% | 2019-03-06 | 1.27 | 440 | 51% | +18.7% | +0.6% | 15% | 2% | 134 / 180 | 15.0 | 26 |
| G8.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +29.6% | -34.5% | 2022-10-12 | 1.40 | 440 | 51% | +18.7% | +0.6% | 15% | 2% | 134 / 180 | 15.0 | 26 |
| G8.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +33.5% | -44.0% | 2022-10-12 | 1.37 | 440 | 51% | +18.7% | +0.6% | 15% | 2% | 134 / 180 | 15.0 | 26 |
| G8.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +36.4% | -25.4% | 2023-02-24 | 1.58 | 645 | 53% | +21.1% | +1.3% | 15% | 1% | 127 / 170 | 20.7 | 26 |
| G8.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +36.2% | -26.3% | 2023-03-13 | 1.57 | 645 | 53% | +20.6% | +2.0% | 15% | 1% | 127 / 170 | 20.7 | 26 |
| G8.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +43.8% | -29.7% | 2023-10-26 | 1.66 | 645 | 53% | +21.1% | +1.3% | 15% | 1% | 127 / 170 | 20.7 | 26 |
| G8.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +42.6% | -31.3% | 2023-10-26 | 1.63 | 645 | 53% | +20.6% | +2.0% | 15% | 1% | 127 / 170 | 20.7 | 26 |
| G8.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +30.2% | -28.9% | 2023-03-13 | 1.30 | 535 | 49% | +18.0% | -0.4% | 14% | 2% | 132 / 180 | 17.9 | 26 |
| G8.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +29.7% | -27.8% | 2023-03-13 | 1.35 | 535 | 49% | +18.0% | -0.4% | 14% | 2% | 132 / 180 | 17.9 | 26 |
| G8.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.9% | -29.5% | 2023-03-13 | 1.25 | 542 | 46% | +14.2% | -1.9% | 13% | 1% | 122 / 163 | 16.4 | 26 |
| G8.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.9% | -32.1% | 2023-03-13 | 1.15 | 413 | 47% | +14.4% | -1.3% | 12% | 1% | 126 / 163 | 12.7 | 26 |
| G8.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +27.9% | -31.7% | 2023-03-13 | 1.18 | 413 | 47% | +14.4% | -1.3% | 12% | 1% | 126 / 163 | 12.7 | 26 |
| G8.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.8% | -30.8% | 2023-03-13 | 1.09 | 388 | 47% | +12.6% | -1.8% | 12% | 1% | 122 / 159 | 11.7 | 26 |
| G8.U100.G67 | month-end | Caution/Exit | drift | storm | +30.9% | -28.8% | 2023-03-13 | 1.31 | 468 | 49% | +20.9% | -0.3% | 14% | 1% | 152 / 197 | 17.0 | 26 |
| G8.U100.G67 | month-end | Caution/Exit | monthly EW | storm | +30.0% | -27.2% | 2023-03-13 | 1.33 | 468 | 49% | +20.9% | -0.3% | 14% | 1% | 152 / 197 | 17.0 | 26 |
| G8.U100.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.5% | -31.5% | 2023-03-13 | 1.26 | 480 | 47% | +17.4% | -0.7% | 13% | 1% | 123 / 176 | 15.6 | 26 |
| G8.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.3% | -27.9% | 2018-12-24 | 1.30 | 468 | 49% | +20.9% | -0.3% | 14% | 1% | 152 / 197 | 17.0 | 26 |
| G8.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.4% | -33.7% | 2019-02-13 | 1.17 | 468 | 49% | +20.9% | -0.3% | 14% | 1% | 152 / 197 | 17.0 | 26 |
| G8.U100.G67 | month-end | Caution/Exit | monthly EW | trend half | +27.0% | -36.2% | 2022-06-14 | 1.28 | 468 | 49% | +20.9% | -0.3% | 14% | 1% | 152 / 197 | 17.0 | 26 |
| G8.U100.G67 | month-end | Caution/Exit | monthly EW | none | +31.2% | -43.5% | 2022-06-14 | 1.26 | 468 | 49% | +20.9% | -0.3% | 14% | 1% | 152 / 197 | 17.0 | 26 |
| S&P 500 | | | | | +12.3% | -33.9% | 2020-03-23 | 0.78 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | G15.U100.G67 | G10.Q75.G67 | G10.U100.G67 | G9.Q75.G67 | G9.U100.G67 | G8.Q75.G67 | G8.U100.G67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +22.5% | +15.6% | +25.0% | +20.5% | +29.0% | +20.7% | +26.3% | +22.7% | +13.4% |
| 2013 | +43.0% | +51.3% | +52.3% | +50.4% | +54.4% | +50.3% | +52.1% | +50.6% | +29.6% |
| 2014 | +13.6% | +20.7% | +14.1% | +21.8% | +14.5% | +25.1% | +19.7% | +26.9% | +11.4% |
| 2015 | +24.6% | +18.7% | +27.1% | +25.8% | +26.5% | +25.9% | +21.9% | +24.2% | -0.7% |
| 2016 | +7.2% | +10.9% | +4.6% | +5.1% | +2.9% | +7.3% | +6.4% | +10.0% | +9.5% |
| 2017 | +66.5% | +60.1% | +76.1% | +71.8% | +77.7% | +74.2% | +80.8% | +78.1% | +19.4% |
| 2018 | +4.9% | +17.5% | +10.9% | +23.0% | +10.7% | +23.5% | +7.8% | +20.2% | -6.2% |
| 2019 | +50.5% | +45.7% | +46.1% | +53.4% | +40.2% | +44.0% | +41.7% | +52.6% | +28.9% |
| 2020 | +60.5% | +71.8% | +82.8% | +92.5% | +96.5% | +105.7% | +100.5% | +115.9% | +16.3% |
| 2021 | +32.9% | +37.5% | +35.5% | +46.3% | +38.9% | +49.5% | +38.5% | +38.4% | +26.9% |
| 2022 | -16.5% | -15.5% | -17.1% | -16.5% | -17.1% | -16.4% | -16.4% | -16.9% | -19.4% |
| 2023 | +24.7% | +29.2% | +29.8% | +33.4% | +28.7% | +30.8% | +27.5% | +30.3% | +24.2% |
| 2024 | +39.0% | +43.3% | +36.6% | +40.3% | +36.0% | +44.3% | +38.6% | +43.7% | +23.3% |
| 2025 | +28.5% | +27.1% | +22.9% | +27.9% | +27.0% | +29.9% | +27.3% | +30.6% | +16.4% |
| 2026 | +5.0% | +11.7% | +6.7% | +8.2% | +2.6% | +4.3% | +3.4% | +4.4% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | G15.U100.G67 | G10.Q75.G67 | G10.U100.G67 | G9.Q75.G67 | G9.U100.G67 | G8.Q75.G67 | G8.U100.G67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +15.4% | +16.5% | +19.6% | +14.1% | +21.5% | +13.9% | +16.9% | +11.3% | +13.4% |
| 2013 | +46.1% | +60.2% | +50.3% | +55.7% | +53.7% | +53.5% | +56.1% | +55.1% | +29.6% |
| 2014 | +16.8% | +23.5% | +13.2% | +17.2% | +13.3% | +17.8% | +15.8% | +17.5% | +11.4% |
| 2015 | +23.7% | +17.7% | +25.6% | +20.2% | +25.9% | +22.7% | +22.0% | +21.1% | -0.7% |
| 2016 | +4.1% | +6.8% | +6.5% | +12.0% | +6.4% | +13.6% | +6.5% | +16.7% | +9.5% |
| 2017 | +56.7% | +53.0% | +69.1% | +64.1% | +69.4% | +66.5% | +73.9% | +72.0% | +19.4% |
| 2018 | +4.2% | +13.5% | +13.6% | +21.5% | +10.9% | +21.5% | +11.2% | +23.4% | -6.2% |
| 2019 | +58.0% | +43.7% | +55.1% | +57.3% | +53.2% | +53.3% | +58.8% | +53.3% | +28.9% |
| 2020 | +73.4% | +71.2% | +75.9% | +81.1% | +83.6% | +81.6% | +95.6% | +96.1% | +16.3% |
| 2021 | +29.9% | +32.9% | +31.2% | +37.5% | +33.1% | +39.1% | +35.0% | +39.6% | +26.9% |
| 2022 | -16.5% | -15.3% | -18.2% | -17.3% | -18.3% | -17.0% | -18.2% | -16.8% | -19.4% |
| 2023 | +23.2% | +25.7% | +25.9% | +33.7% | +26.7% | +34.4% | +25.4% | +34.2% | +24.2% |
| 2024 | +46.2% | +45.4% | +48.0% | +45.1% | +44.5% | +46.3% | +42.9% | +44.4% | +23.3% |
| 2025 | +29.5% | +28.9% | +26.0% | +29.0% | +27.6% | +25.5% | +24.7% | +26.8% | +16.4% |
| 2026 | +7.6% | +13.2% | +6.2% | +2.9% | -0.3% | -3.1% | -0.2% | -2.1% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | G15.U100.G67 | G10.Q75.G67 | G10.U100.G67 | G9.Q75.G67 | G9.U100.G67 | G8.Q75.G67 | G8.U100.G67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +22.7% | +15.4% | +25.5% | +20.0% | +29.4% | +20.3% | +26.7% | +22.3% | +13.4% |
| 2013 | +44.9% | +51.4% | +56.7% | +50.7% | +59.0% | +50.7% | +56.9% | +51.0% | +29.6% |
| 2014 | +17.8% | +25.6% | +19.8% | +28.9% | +20.5% | +33.2% | +26.7% | +35.8% | +11.4% |
| 2015 | +25.8% | +19.7% | +28.5% | +26.9% | +28.6% | +27.3% | +24.9% | +26.1% | -0.7% |
| 2016 | +5.7% | +8.8% | +3.7% | +3.0% | +0.8% | +5.0% | +3.2% | +7.3% | +9.5% |
| 2017 | +68.2% | +62.1% | +78.5% | +73.0% | +80.3% | +74.8% | +82.4% | +78.6% | +19.4% |
| 2018 | +4.5% | +17.5% | +10.9% | +23.7% | +10.9% | +24.2% | +7.4% | +19.5% | -6.2% |
| 2019 | +49.4% | +45.9% | +43.4% | +50.1% | +38.5% | +41.8% | +39.9% | +50.1% | +28.9% |
| 2020 | +64.4% | +75.6% | +87.2% | +97.9% | +101.3% | +111.5% | +106.2% | +122.4% | +16.3% |
| 2021 | +33.4% | +37.5% | +34.7% | +45.1% | +37.7% | +48.0% | +36.1% | +36.8% | +26.9% |
| 2022 | -16.7% | -15.8% | -17.3% | -16.7% | -17.4% | -16.6% | -16.7% | -17.3% | -19.4% |
| 2023 | +23.2% | +28.4% | +29.0% | +33.8% | +28.1% | +30.2% | +27.2% | +30.1% | +24.2% |
| 2024 | +41.0% | +43.3% | +36.5% | +39.0% | +35.9% | +44.2% | +38.5% | +42.8% | +23.3% |
| 2025 | +26.7% | +26.2% | +20.3% | +25.8% | +24.0% | +27.2% | +24.1% | +27.7% | +16.4% |
| 2026 | +3.8% | +9.8% | +5.9% | +7.2% | +2.4% | +3.1% | +2.9% | +3.5% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +62.2% | +102.8% | +20.8% | +61.1% |  | +61.7% |
| G15.Q75.G67 | daily | monthly EW | storm | +63.1% | +100.4% | +21.9% | +59.7% |  | +61.3% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +58.8% | +111.3% | +23.8% | +53.4% |  | +61.8% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +60.6% | +108.2% | +24.3% | +53.0% |  | +61.5% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +60.9% | +104.1% | +24.2% | +53.2% |  | +60.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +62.0% | +100.1% | +25.7% | +53.1% |  | +60.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +59.5% | +98.0% | +26.1% | +52.3% |  | +59.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +66.1% | +95.1% | +26.5% | +49.8% |  | +59.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +65.3% | +99.3% | +26.5% | +49.5% |  | +60.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +59.6% | +103.9% | +23.7% | +43.5% |  | +57.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +62.4% | +108.4% | +26.4% | +50.9% |  | +62.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +65.4% | +115.1% | +23.9% | +54.8% |  | +64.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +63.7% | +110.4% | +23.5% | +53.0% |  | +62.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +65.8% | +113.4% | +24.9% | +51.9% |  | +64.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +42.9% | +79.1% | +22.7% | +38.0% |  | +45.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +25.6% | +59.9% | +19.6% | +24.0% |  | +32.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +47.4% | +90.3% | +27.5% | +42.3% |  | +51.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +72.0% | +125.2% | +37.3% | +62.7% |  | +74.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +32.6% | +64.3% | +20.7% | +30.8% |  | +37.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +38.2% | +78.6% | +27.9% | +29.1% |  | +43.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +32.6% | +61.5% | +22.2% | +30.8% |  | +36.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +37.4% | +73.3% | +18.3% | +36.0% |  | +41.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +103.1% | +154.7% | +26.4% | +84.3% |  | +92.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +76.1% | +115.4% | +23.2% | +61.9% |  | +69.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +76.1% | +114.9% | +23.9% | +54.4% |  | +67.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +61.8% | +90.1% | +25.7% | +51.8% |  | +57.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +66.0% | +103.6% | +25.7% | +57.2% |  | +63.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +88.2% | +133.4% | +25.7% | +74.8% |  | +80.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +70.1% | +117.1% | +25.7% | +62.9% |  | +68.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +92.7% | +148.3% | +25.7% | +80.9% |  | +86.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +91.9% | +150.6% | +25.7% | +80.7% |  | +87.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +69.8% | +117.2% | +25.7% | +53.7% |  | +66.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +95.4% | +143.6% | +25.7% | +69.2% |  | +83.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +98.0% | +160.3% | +25.7% | +71.6% |  | +88.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +99.1% | +161.7% | +25.7% | +74.7% |  | +90.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +62.0% | +100.1% | +24.4% | +53.1% |  | +59.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +103.1% | +154.7% | +24.4% | +84.3% |  | +91.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +103.1% | +154.7% | +25.7% | +84.3% |  | +92.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +62.0% | +100.1% | +26.4% | +53.1% |  | +60.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +62.0% | +100.1% | +51.9% | +53.1% |  | +66.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +62.0% | +100.1% | +20.6% | +53.1% |  | +59.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +62.0% | +100.1% | +26.4% | +53.1% |  | +60.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +62.0% | +100.1% | +50.0% | +53.1% |  | +66.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +62.0% | +100.1% | +28.1% | +53.1% |  | +60.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +103.1% | +154.7% | +28.1% | +84.3% |  | +92.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +103.1% | +154.7% | +53.9% | +84.3% |  | +99.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +103.1% | +154.7% | +25.0% | +84.3% |  | +91.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +103.1% | +154.7% | +28.1% | +84.3% |  | +92.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +103.1% | +154.7% | +52.0% | +84.3% |  | +98.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +64.2% | +117.1% | +50.8% | +83.9% |  | +79.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +73.9% | +137.9% | +52.0% | +84.3% |  | +87.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +84.0% | +149.4% | +52.0% | +84.3% |  | +92.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +92.1% | +153.9% | +52.0% | +84.3% |  | +95.6% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +57.6% | +103.8% | +22.3% | +64.9% |  | +62.1% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +58.3% | +100.0% | +24.3% | +62.4% |  | +61.3% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +68.1% | +124.8% | +35.5% | +72.9% |  | +75.3% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +96.1% | +153.2% | +44.4% | +94.7% |  | +97.1% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +55.6% | +115.0% | +14.7% | +62.3% |  | +61.9% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +56.2% | +113.5% | +15.0% | +57.9% |  | +60.6% |
| G15.Q75.G67 | month-end | drift | storm | +66.6% | +120.6% | +22.5% | +62.4% |  | +68.0% |
| G15.Q75.G67 | month-end | monthly EW | storm | +67.2% | +114.8% | +24.1% | +59.1% |  | +66.3% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +45.6% | +86.9% | +20.4% | +42.8% |  | +48.9% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +26.3% | +62.0% | +16.8% | +27.9% |  | +33.3% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +49.2% | +100.3% | +27.4% | +47.6% |  | +56.1% |
| G15.Q75.G67 | month-end | monthly EW | none | +75.4% | +145.7% | +35.8% | +69.7% |  | +81.7% |
| G15.U100.G67 | daily | drift | storm | +59.6% | +108.5% | +23.3% | +61.8% |  | +63.3% |
| G15.U100.G67 | daily | monthly EW | storm | +57.7% | +103.8% | +23.8% | +60.8% |  | +61.5% |
| G15.U100.G67 | daily, 3-day confirmation | drift | storm | +46.7% | +118.8% | +26.4% | +56.1% |  | +62.0% |
| G15.U100.G67 | daily, 3-day confirmation | monthly EW | storm | +47.2% | +116.2% | +25.7% | +55.9% |  | +61.2% |
| G15.U100.G67 | daily, 5-day confirmation | drift | storm | +56.3% | +115.3% | +29.5% | +51.3% |  | +63.1% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | storm | +55.8% | +112.0% | +30.4% | +51.4% |  | +62.4% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +53.6% | +107.2% | +31.0% | +51.0% |  | +60.7% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +37.5% | +84.6% | +25.9% | +38.3% |  | +46.6% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +20.9% | +60.1% | +21.4% | +25.9% |  | +32.1% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | trend half | +41.4% | +94.8% | +30.3% | +42.6% |  | +52.3% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | none | +64.3% | +135.2% | +40.3% | +60.8% |  | +75.2% |
| G15.U100.G67 | daily, 5-day confirmation, list join | drift | storm | +52.4% | +113.1% | +26.6% | +61.0% |  | +63.3% |
| G15.U100.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +51.0% | +109.7% | +28.4% | +58.7% |  | +61.9% |
| G15.U100.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +62.4% | +117.0% | +14.5% | +54.2% |  | +62.0% |
| G15.U100.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +59.0% | +113.3% | +14.9% | +51.2% |  | +59.6% |
| G15.U100.G67 | month-end | drift | storm | +54.2% | +114.9% | +25.4% | +61.0% |  | +63.9% |
| G15.U100.G67 | month-end | monthly EW | storm | +52.7% | +107.9% | +26.8% | +57.9% |  | +61.3% |
| G15.U100.G67 | month-end | monthly EW | storm + trend half | +34.1% | +82.4% | +22.3% | +43.4% |  | +45.6% |
| G15.U100.G67 | month-end | monthly EW | storm + trend out | +17.4% | +59.6% | +17.8% | +30.0% |  | +31.2% |
| G15.U100.G67 | month-end | monthly EW | trend half | +37.6% | +94.8% | +28.6% | +48.0% |  | +52.2% |
| G15.U100.G67 | month-end | monthly EW | none | +60.3% | +136.0% | +36.6% | +68.0% |  | +75.2% |
| G10.Q75.G67 | daily | drift | storm | +59.3% | +129.2% | +26.6% | +50.4% |  | +66.4% |
| G10.Q75.G67 | daily | monthly EW | storm | +62.2% | +124.5% | +27.3% | +49.4% |  | +65.8% |
| G10.Q75.G67 | daily, 3-day confirmation | drift | storm | +59.6% | +148.9% | +29.8% | +48.3% |  | +71.6% |
| G10.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +62.6% | +144.6% | +29.2% | +47.6% |  | +71.0% |
| G10.Q75.G67 | daily, 5-day confirmation | drift | storm | +55.2% | +133.9% | +30.1% | +44.2% |  | +65.8% |
| G10.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +58.0% | +129.3% | +30.9% | +44.0% |  | +65.6% |
| G10.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +54.6% | +125.6% | +30.4% | +42.4% |  | +63.2% |
| G10.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +38.0% | +102.9% | +28.2% | +29.0% |  | +49.5% |
| G10.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +20.1% | +78.9% | +25.4% | +15.1% |  | +34.9% |
| G10.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +42.7% | +119.6% | +30.1% | +33.2% |  | +56.4% |
| G10.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +68.5% | +168.1% | +38.6% | +53.3% |  | +82.1% |
| G10.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +58.7% | +133.4% | +27.3% | +50.8% |  | +67.6% |
| G10.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +60.7% | +127.1% | +29.5% | +49.7% |  | +66.8% |
| G10.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +56.3% | +142.2% | +15.4% | +54.3% |  | +67.1% |
| G10.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +59.0% | +140.0% | +15.1% | +54.4% |  | +67.1% |
| G10.Q75.G67 | month-end | drift | storm | +63.3% | +130.9% | +25.5% | +55.0% |  | +68.7% |
| G10.Q75.G67 | month-end | monthly EW | storm | +65.2% | +120.7% | +26.9% | +52.2% |  | +66.3% |
| G10.Q75.G67 | month-end | monthly EW | storm + trend half | +43.3% | +91.5% | +24.4% | +36.5% |  | +48.9% |
| G10.Q75.G67 | month-end | monthly EW | storm + trend out | +23.9% | +65.6% | +21.8% | +22.1% |  | +33.4% |
| G10.Q75.G67 | month-end | monthly EW | trend half | +47.3% | +104.2% | +30.1% | +41.1% |  | +55.7% |
| G10.Q75.G67 | month-end | monthly EW | none | +74.1% | +149.9% | +36.1% | +62.5% |  | +80.7% |
| G10.U100.G67 | daily | drift | storm | +73.9% | +137.9% | +35.0% | +55.1% |  | +75.5% |
| G10.U100.G67 | daily | monthly EW | storm | +74.0% | +133.4% | +34.7% | +53.9% |  | +74.0% |
| G10.U100.G67 | daily, 3-day confirmation | drift | storm | +61.4% | +145.8% | +32.7% | +49.9% |  | +72.5% |
| G10.U100.G67 | daily, 3-day confirmation | monthly EW | storm | +62.3% | +143.5% | +30.8% | +48.5% |  | +71.3% |
| G10.U100.G67 | daily, 5-day confirmation | drift | storm | +60.8% | +138.9% | +35.2% | +47.3% |  | +70.6% |
| G10.U100.G67 | daily, 5-day confirmation | monthly EW | storm | +64.0% | +135.4% | +34.7% | +46.8% |  | +70.2% |
| G10.U100.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +62.0% | +129.0% | +33.9% | +46.3% |  | +67.8% |
| G10.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +44.5% | +104.6% | +31.2% | +32.9% |  | +53.3% |
| G10.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +26.8% | +77.1% | +27.6% | +20.0% |  | +37.9% |
| G10.U100.G67 | daily, 5-day confirmation | monthly EW | trend half | +48.7% | +115.9% | +32.9% | +37.4% |  | +58.7% |
| G10.U100.G67 | daily, 5-day confirmation | monthly EW | none | +73.3% | +161.1% | +40.4% | +56.6% |  | +82.9% |
| G10.U100.G67 | daily, 5-day confirmation, list join | drift | storm | +69.4% | +129.5% | +37.4% | +52.5% |  | +72.2% |
| G10.U100.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +70.2% | +125.2% | +38.4% | +50.8% |  | +71.1% |
| G10.U100.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +73.7% | +144.6% | +16.1% | +51.9% |  | +71.6% |
| G10.U100.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +73.7% | +142.4% | +16.0% | +50.3% |  | +70.6% |
| G10.U100.G67 | month-end | drift | storm | +67.9% | +130.7% | +33.5% | +53.3% |  | +71.3% |
| G10.U100.G67 | month-end | monthly EW | storm | +67.5% | +120.2% | +35.0% | +49.6% |  | +68.1% |
| G10.U100.G67 | month-end | monthly EW | storm + trend half | +47.3% | +92.5% | +31.2% | +36.0% |  | +51.7% |
| G10.U100.G67 | month-end | monthly EW | storm + trend out | +29.0% | +67.7% | +27.4% | +23.4% |  | +36.9% |
| G10.U100.G67 | month-end | monthly EW | trend half | +51.1% | +105.3% | +36.9% | +40.5% |  | +58.4% |
| G10.U100.G67 | month-end | monthly EW | none | +75.9% | +149.4% | +42.9% | +59.4% |  | +81.9% |
| G9.Q75.G67 | daily | drift | storm | +55.6% | +133.1% | +27.2% | +44.1% |  | +65.0% |
| G9.Q75.G67 | daily | monthly EW | storm | +58.1% | +128.2% | +27.8% | +43.8% |  | +64.5% |
| G9.Q75.G67 | daily, 3-day confirmation | drift | storm | +49.0% | +160.5% | +28.6% | +41.4% |  | +69.9% |
| G9.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +51.1% | +156.4% | +27.8% | +40.9% |  | +69.1% |
| G9.Q75.G67 | daily, 5-day confirmation | drift | storm | +49.6% | +148.0% | +29.2% | +41.7% |  | +67.1% |
| G9.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +51.5% | +143.4% | +29.9% | +41.5% |  | +66.6% |
| G9.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +49.1% | +137.2% | +31.1% | +40.8% |  | +64.5% |
| G9.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +32.3% | +110.4% | +27.7% | +27.6% |  | +49.5% |
| G9.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +15.2% | +81.3% | +25.5% | +14.7% |  | +34.2% |
| G9.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +36.9% | +127.3% | +34.1% | +31.6% |  | +57.5% |
| G9.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +61.5% | +182.9% | +40.5% | +50.2% |  | +83.8% |
| G9.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +52.4% | +141.5% | +27.5% | +49.3% |  | +67.7% |
| G9.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +53.7% | +135.4% | +29.5% | +48.0% |  | +66.7% |
| G9.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +47.5% | +139.6% | +13.1% | +44.5% |  | +61.2% |
| G9.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +49.7% | +137.0% | +12.8% | +45.3% |  | +61.2% |
| G9.Q75.G67 | month-end | drift | storm | +61.4% | +138.3% | +26.3% | +50.9% |  | +69.2% |
| G9.Q75.G67 | month-end | monthly EW | storm | +63.3% | +127.4% | +27.8% | +48.5% |  | +66.7% |
| G9.Q75.G67 | month-end | monthly EW | storm + trend half | +41.8% | +95.3% | +25.2% | +33.4% |  | +48.9% |
| G9.Q75.G67 | month-end | monthly EW | storm + trend out | +22.7% | +67.0% | +22.7% | +19.6% |  | +33.0% |
| G9.Q75.G67 | month-end | monthly EW | trend half | +45.8% | +106.7% | +32.3% | +37.9% |  | +55.7% |
| G9.Q75.G67 | month-end | monthly EW | none | +72.2% | +154.1% | +39.0% | +58.5% |  | +80.9% |
| G9.U100.G67 | daily | drift | storm | +64.9% | +144.4% | +33.7% | +47.9% |  | +72.7% |
| G9.U100.G67 | daily | monthly EW | storm | +64.8% | +139.5% | +34.7% | +48.5% |  | +71.9% |
| G9.U100.G67 | daily, 3-day confirmation | drift | storm | +48.8% | +166.7% | +27.6% | +43.6% |  | +71.7% |
| G9.U100.G67 | daily, 3-day confirmation | monthly EW | storm | +47.7% | +164.3% | +26.8% | +43.8% |  | +70.6% |
| G9.U100.G67 | daily, 5-day confirmation | drift | storm | +51.9% | +155.4% | +31.3% | +42.1% |  | +70.2% |
| G9.U100.G67 | daily, 5-day confirmation | monthly EW | storm | +54.0% | +151.6% | +31.8% | +42.5% |  | +70.0% |
| G9.U100.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +54.4% | +144.3% | +32.4% | +42.5% |  | +68.4% |
| G9.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +35.7% | +115.0% | +28.1% | +29.1% |  | +52.0% |
| G9.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +19.1% | +83.0% | +24.3% | +16.6% |  | +35.7% |
| G9.U100.G67 | daily, 5-day confirmation | monthly EW | trend half | +39.6% | +125.9% | +29.5% | +33.2% |  | +57.0% |
| G9.U100.G67 | daily, 5-day confirmation | monthly EW | none | +62.7% | +176.7% | +37.2% | +51.6% |  | +82.0% |
| G9.U100.G67 | daily, 5-day confirmation, list join | drift | storm | +55.6% | +136.0% | +35.3% | +50.5% |  | +69.3% |
| G9.U100.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +57.0% | +131.2% | +37.4% | +49.2% |  | +68.7% |
| G9.U100.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +67.3% | +149.6% | +17.1% | +45.0% |  | +69.8% |
| G9.U100.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +66.3% | +147.3% | +17.5% | +45.4% |  | +69.1% |
| G9.U100.G67 | month-end | drift | storm | +62.9% | +134.0% | +33.7% | +47.5% |  | +69.5% |
| G9.U100.G67 | month-end | monthly EW | storm | +63.4% | +122.8% | +35.7% | +45.0% |  | +66.7% |
| G9.U100.G67 | month-end | monthly EW | storm + trend half | +43.6% | +94.2% | +32.0% | +31.5% |  | +50.3% |
| G9.U100.G67 | month-end | monthly EW | storm + trend out | +25.7% | +68.7% | +28.2% | +18.9% |  | +35.4% |
| G9.U100.G67 | month-end | monthly EW | trend half | +47.3% | +106.4% | +39.8% | +35.9% |  | +57.4% |
| G9.U100.G67 | month-end | monthly EW | none | +71.5% | +150.5% | +46.9% | +54.9% |  | +81.0% |
| G8.Q75.G67 | daily | drift | storm | +57.4% | +146.0% | +27.1% | +44.4% |  | +68.7% |
| G8.Q75.G67 | daily | monthly EW | storm | +60.1% | +140.7% | +27.8% | +44.1% |  | +68.2% |
| G8.Q75.G67 | daily, 3-day confirmation | drift | storm | +48.4% | +163.1% | +28.5% | +42.9% |  | +70.7% |
| G8.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +50.7% | +158.3% | +27.5% | +42.3% |  | +69.7% |
| G8.Q75.G67 | daily, 5-day confirmation | drift | storm | +51.0% | +153.8% | +28.3% | +41.3% |  | +68.6% |
| G8.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +53.0% | +148.1% | +28.6% | +41.1% |  | +67.7% |
| G8.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +50.7% | +140.5% | +29.8% | +40.3% |  | +65.4% |
| G8.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +33.0% | +115.0% | +26.6% | +27.2% |  | +50.5% |
| G8.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +15.2% | +85.7% | +24.6% | +14.3% |  | +34.9% |
| G8.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +37.5% | +132.2% | +34.7% | +31.1% |  | +58.9% |
| G8.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +63.2% | +188.4% | +41.9% | +49.8% |  | +85.8% |
| G8.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +55.4% | +153.1% | +26.4% | +48.8% |  | +70.9% |
| G8.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +56.6% | +146.3% | +28.1% | +47.6% |  | +69.7% |
| G8.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +47.4% | +151.9% | +12.9% | +48.5% |  | +65.2% |
| G8.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +49.9% | +149.4% | +12.6% | +49.4% |  | +65.3% |
| G8.Q75.G67 | month-end | drift | storm | +67.1% | +152.7% | +25.0% | +50.9% |  | +73.9% |
| G8.Q75.G67 | month-end | monthly EW | storm | +69.5% | +141.6% | +26.5% | +48.0% |  | +71.4% |
| G8.Q75.G67 | month-end | monthly EW | storm + trend half | +46.2% | +104.8% | +24.3% | +32.7% |  | +52.0% |
| G8.Q75.G67 | month-end | monthly EW | storm + trend out | +25.6% | +73.0% | +22.0% | +18.7% |  | +34.8% |
| G8.Q75.G67 | month-end | monthly EW | trend half | +50.2% | +117.2% | +32.8% | +37.4% |  | +59.4% |
| G8.Q75.G67 | month-end | monthly EW | none | +78.7% | +170.8% | +39.4% | +58.4% |  | +86.8% |
| G8.U100.G67 | daily | drift | storm | +57.6% | +158.3% | +33.6% | +47.2% |  | +74.2% |
| G8.U100.G67 | daily | monthly EW | storm | +58.1% | +153.1% | +34.7% | +47.5% |  | +73.4% |
| G8.U100.G67 | daily, 3-day confirmation | drift | storm | +40.7% | +173.0% | +28.4% | +43.0% |  | +71.3% |
| G8.U100.G67 | daily, 3-day confirmation | monthly EW | storm | +40.7% | +169.9% | +27.4% | +43.2% |  | +70.3% |
| G8.U100.G67 | daily, 5-day confirmation | drift | storm | +60.7% | +165.1% | +31.1% | +41.5% |  | +74.6% |
| G8.U100.G67 | daily, 5-day confirmation | monthly EW | storm | +63.2% | +160.1% | +31.4% | +42.1% |  | +74.2% |
| G8.U100.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +63.0% | +146.8% | +33.0% | +42.4% |  | +71.3% |
| G8.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +43.7% | +119.2% | +28.0% | +28.7% |  | +54.9% |
| G8.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +26.0% | +83.8% | +24.6% | +16.2% |  | +37.7% |
| G8.U100.G67 | daily, 5-day confirmation | monthly EW | trend half | +47.9% | +128.9% | +36.1% | +32.8% |  | +61.4% |
| G8.U100.G67 | daily, 5-day confirmation | monthly EW | none | +72.4% | +182.5% | +44.9% | +51.2% |  | +87.8% |
| G8.U100.G67 | daily, 5-day confirmation, list join | drift | storm | +61.1% | +145.9% | +34.6% | +49.2% |  | +72.7% |
| G8.U100.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +62.5% | +140.8% | +36.7% | +47.9% |  | +72.0% |
| G8.U100.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +57.5% | +162.8% | +17.8% | +42.7% |  | +70.2% |
| G8.U100.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +57.8% | +160.6% | +18.1% | +43.1% |  | +69.9% |
| G8.U100.G67 | month-end | drift | storm | +62.9% | +151.0% | +33.5% | +47.0% |  | +73.6% |
| G8.U100.G67 | month-end | monthly EW | storm | +63.4% | +139.5% | +35.6% | +44.0% |  | +70.6% |
| G8.U100.G67 | month-end | monthly EW | storm + trend half | +43.6% | +104.4% | +31.9% | +30.8% |  | +52.7% |
| G8.U100.G67 | month-end | monthly EW | storm + trend out | +25.7% | +73.8% | +28.3% | +18.5% |  | +36.6% |
| G8.U100.G67 | month-end | monthly EW | trend half | +47.3% | +115.6% | +39.8% | +35.2% |  | +59.5% |
| G8.U100.G67 | month-end | monthly EW | none | +71.5% | +165.2% | +46.9% | +53.7% |  | +84.3% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm [executed one close later] | -27.0% | -21.6% | -24.9% | -25.0% | -20.4% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -27.7% | -22.0% | -21.7% | -21.8% | -20.8% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -28.0% | -21.9% | -21.7% | -21.5% | -20.8% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -24.6% | -22.8% | -22.8% | -22.9% | -20.8% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -25.7% | -22.5% | -24.6% | -23.4% | -23.2% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -28.1% | -22.7% | -24.7% | -23.5% | -26.7% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -29.2% | -22.7% | -25.6% | -23.3% | -22.9% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -27.6% | -22.7% | -25.6% | -23.9% | -22.9% |
| G15.Q75.G67 | storm + trend half | -27.3% | -17.4% | -23.9% | -19.5% | -19.2% |
| G15.Q75.G67 | storm + trend out | -28.6% | -12.3% | -23.9% | -15.9% | -17.4% |
| G15.Q75.G67 | trend half | -29.2% | -23.3% | -31.5% | -20.2% | -19.2% |
| G15.Q75.G67 | none | -30.6% | -33.5% | -37.5% | -24.5% | -21.3% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -20.5% | -13.9% | -22.8% | -16.1% | -15.0% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -21.8% | -16.5% | -23.9% | -18.5% | -19.1% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -20.5% | -13.9% | -29.1% | -16.1% | -15.0% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -20.9% | -19.8% | -18.7% | -18.5% | -19.1% |
| G15.Q75.G67 | storm, V-shape 2x all | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm + V 1x all | -26.7% | -22.1% | -23.5% | -23.1% | -21.3% |
| G15.Q75.G67 | storm + V 2x top-quartile | -26.7% | -22.1% | -23.5% | -23.1% | -21.3% |
| G15.Q75.G67 | storm + V 2x all | -26.7% | -22.1% | -23.5% | -23.1% | -21.3% |
| G15.Q75.G67 | storm + V 3x top-quartile | -26.7% | -22.1% | -23.5% | -23.1% | -21.3% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -26.7% | -22.1% | -23.5% | -23.1% | -21.3% |
| G15.Q75.G67 | storm + V stop-sized all | -26.7% | -22.1% | -23.5% | -23.1% | -21.3% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm + V 2x all, index exit | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm, 2x in V windows | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.U100.G67 | storm | -22.5% | -22.4% | -22.1% | -21.6% | -20.9% |
| G15.U100.G67 | storm [executed one close later] | -23.1% | -21.5% | -23.1% | -23.6% | -20.2% |
| G15.U100.G67 | storm + trend half | -25.2% | -18.4% | -22.1% | -18.4% | -18.7% |
| G15.U100.G67 | storm + trend out | -28.5% | -14.3% | -22.1% | -15.2% | -16.5% |
| G15.U100.G67 | trend half | -26.8% | -23.6% | -28.5% | -19.2% | -18.7% |
| G15.U100.G67 | none | -25.8% | -32.4% | -35.2% | -23.2% | -20.9% |
| G10.Q75.G67 | storm | -26.4% | -23.2% | -25.6% | -23.9% | -23.9% |
| G10.Q75.G67 | storm [executed one close later] | -28.2% | -21.6% | -27.4% | -25.4% | -22.9% |
| G10.Q75.G67 | storm + trend half | -28.1% | -18.3% | -25.6% | -19.8% | -21.7% |
| G10.Q75.G67 | storm + trend out | -30.5% | -13.4% | -25.6% | -15.7% | -19.7% |
| G10.Q75.G67 | trend half | -29.3% | -24.7% | -30.8% | -20.5% | -21.7% |
| G10.Q75.G67 | none | -28.9% | -35.2% | -34.7% | -25.2% | -23.9% |
| G10.U100.G67 | storm | -23.8% | -21.3% | -24.7% | -22.1% | -23.8% |
| G10.U100.G67 | storm [executed one close later] | -24.6% | -19.8% | -26.5% | -23.7% | -23.2% |
| G10.U100.G67 | storm + trend half | -27.3% | -18.2% | -24.7% | -18.4% | -21.6% |
| G10.U100.G67 | storm + trend out | -31.4% | -15.2% | -24.7% | -14.7% | -19.4% |
| G10.U100.G67 | trend half | -28.4% | -22.1% | -29.8% | -19.2% | -21.6% |
| G10.U100.G67 | none | -26.1% | -29.1% | -32.7% | -23.6% | -23.8% |
| G9.Q75.G67 | storm | -26.4% | -22.2% | -25.5% | -23.6% | -25.4% |
| G9.Q75.G67 | storm [executed one close later] | -28.2% | -20.6% | -27.2% | -25.1% | -24.4% |
| G9.Q75.G67 | storm + trend half | -28.1% | -17.6% | -25.5% | -19.6% | -23.1% |
| G9.Q75.G67 | storm + trend out | -30.5% | -12.9% | -25.5% | -15.5% | -21.2% |
| G9.Q75.G67 | trend half | -29.3% | -24.9% | -30.6% | -20.2% | -23.1% |
| G9.Q75.G67 | none | -28.9% | -35.8% | -33.4% | -24.9% | -25.4% |
| G9.U100.G67 | storm | -23.7% | -21.3% | -24.2% | -22.1% | -25.6% |
| G9.U100.G67 | storm [executed one close later] | -24.5% | -19.8% | -26.1% | -23.7% | -24.9% |
| G9.U100.G67 | storm + trend half | -27.2% | -18.2% | -24.2% | -18.5% | -23.1% |
| G9.U100.G67 | storm + trend out | -31.3% | -15.2% | -24.2% | -14.9% | -20.8% |
| G9.U100.G67 | trend half | -28.3% | -22.1% | -29.3% | -19.2% | -23.1% |
| G9.U100.G67 | none | -26.0% | -29.1% | -32.3% | -23.6% | -25.6% |
| G8.Q75.G67 | storm | -25.6% | -22.1% | -25.1% | -23.3% | -26.0% |
| G8.Q75.G67 | storm [executed one close later] | -27.7% | -20.6% | -27.2% | -24.9% | -24.9% |
| G8.Q75.G67 | storm + trend half | -28.1% | -17.4% | -25.1% | -19.4% | -23.4% |
| G8.Q75.G67 | storm + trend out | -31.2% | -12.7% | -25.1% | -15.4% | -21.2% |
| G8.Q75.G67 | trend half | -29.3% | -24.7% | -34.3% | -20.1% | -23.4% |
| G8.Q75.G67 | none | -28.2% | -35.8% | -43.9% | -24.6% | -26.0% |
| G8.U100.G67 | storm | -23.9% | -21.0% | -24.4% | -21.4% | -25.9% |
| G8.U100.G67 | storm [executed one close later] | -24.7% | -19.3% | -25.8% | -23.1% | -25.3% |
| G8.U100.G67 | storm + trend half | -27.0% | -17.7% | -24.4% | -17.8% | -23.4% |
| G8.U100.G67 | storm + trend out | -30.9% | -14.4% | -24.4% | -14.2% | -20.9% |
| G8.U100.G67 | trend half | -28.2% | -22.5% | -33.7% | -18.6% | -23.4% |
| G8.U100.G67 | none | -26.2% | -30.4% | -43.3% | -22.9% | -25.9% |
| exposure: storm (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.4% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 46; median capture 27%, median share of time held 42%, median round trips 5, median re-buy price vs the previous exit +25.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 5 | 27% | +6125% | +56% | 11% | -48% | -16% | +67% | +35% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 9 | 39% | +5097% | +216% | 29% | -85% | -23% | +191% | +21% |
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 5 | 48% | +4705% | +757% | 55% | -30% | +5% | +227% | +15% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 12 | 35% | +3999% | +21% | 5% | -59% | -27% | +45% | +18% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 5 | 31% | +2777% | +114% | 23% | -66% | -15% | +120% | +87% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 36% | +2351% | +14% | 4% | -69% | -27% | +37% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 2 | 15% | +2059% | -11% | -4% | -73% | -34% | +34% | +2335% |
| TDG | 2012-08-22 → 2024-11-27 | 12.3 | 3 | 31% | +1898% | +120% | 26% | -63% | -6% | +127% | +326% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 7% | +1825% | -11% | -4% | -61% | -5% | -0% | +54% |
| HEI | 2013-01-30 → 2025-10-31 | 12.8 | 3 | 11% | +1646% | +19% | 6% | -58% | -9% | +23% | +548% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +232% | 43% | -51% | -14% | +104% | +12% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 33% | +1506% | +90% | 23% | -33% | -7% | +76% | +9% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 49% | +1456% | +179% | 37% | -48% | -23% | +105% | +26% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 54% | +1437% | +1249% | 95% | -64% | -10% | +753% | -0% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 11 | 42% | +1265% | +104% | 27% | -53% | -11% | +59% | +20% |
| DPLM.L | 2012-02-01 → 2026-11-19 | 14.8 | 14 | 41% | +1252% | -5% | -2% | -48% | -19% | +17% | +16% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 7 | 43% | +1184% | +114% | 30% | -34% | -13% | +97% | +18% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 19% | +1130% | +16% | 6% | -56% | -4% | +14% | +237% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 48% | +986% | +40% | 14% | -51% | -19% | +83% | +20% |
| FIX | 2023-06-15 → 2026-08-07 | 3.1 | 3 | 89% | +953% | +586% | 82% | -46% | -5% | +240% | +24% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 54% | +856% | +84% | 27% | -37% | -21% | +43% | +30% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 3 | 48% | +816% | +72% | 24% | -48% | -28% | +102% | +138% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 54; median capture 30%, median share of time held 47%, median round trips 7, median re-buy price vs the previous exit +19.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -50% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 5 | 27% | +6125% | +56% | 11% | -48% | -16% | +67% | +35% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 9 | 39% | +5097% | +225% | 30% | -85% | -23% | +191% | +21% |
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 10 | 74% | +4705% | +1333% | 69% | -30% | -19% | +227% | +13% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 14 | 38% | +3999% | +13% | 3% | -59% | -27% | +45% | +17% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| PANW | 2014-02-07 → 2026-11-12 | 12.8 | 12 | 47% | +2844% | +98% | 20% | -48% | -23% | +105% | +25% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 6 | 34% | +2777% | +95% | 20% | -66% | -15% | +120% | +36% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 16 | 41% | +2351% | +29% | 8% | -69% | -27% | +37% | +14% |
| MPWR | 2015-11-03 → 2026-07-22 | 10.7 | 9 | 63% | +2341% | +432% | 52% | -52% | -19% | +122% | +21% |
| TDG | 2012-08-22 → 2025-08-21 | 13.0 | 7 | 49% | +2128% | +143% | 29% | -63% | -13% | +127% | +30% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 2 | 15% | +2059% | -11% | -4% | -73% | -34% | +34% | +2335% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 7% | +1825% | -11% | -4% | -61% | -5% | -0% | +54% |
| HEI | 2013-01-30 → 2026-12-31 | 13.9 | 10 | 46% | +1739% | +253% | 43% | -58% | -14% | +147% | +15% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +232% | 43% | -51% | -14% | +104% | +12% |
| ASML.AS | 2012-02-14 → 2024-07-30 | 12.5 | 7 | 32% | +1577% | +91% | 23% | -56% | -4% | +81% | +36% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 6 | 24% | +1555% | +105% | 25% | -64% | -9% | +55% | +16% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 5 | 36% | +1506% | +70% | 19% | -33% | -11% | +76% | +13% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 54% | +1437% | +1249% | 95% | -64% | -10% | +753% | -0% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 14 | 52% | +1265% | +133% | 32% | -53% | -11% | +59% | +18% |
| DPLM.L | 2012-02-01 → 2026-11-19 | 14.8 | 15 | 51% | +1252% | +40% | 13% | -48% | -19% | +25% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 7 | 43% | +1184% | +114% | 30% | -34% | -13% | +97% | +18% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |
| LRCX | 2014-03-21 → 2022-01-26 | 7.9 | 8 | 43% | +1090% | +43% | 14% | -45% | -17% | +46% | +12% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 48% | +986% | +40% | 14% | -51% | -19% | +83% | +20% |
| UTHR | 2012-07-25 → 2026-07-01 | 13.9 | 6 | 26% | +986% | +168% | 41% | -60% | -8% | +59% | +31% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 61; median capture 46%, median share of time held 61%, median round trips 3, median re-buy price vs the previous exit +39.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -12%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-02-28 | 10.0 | 3 | 78% | +7825% | +2298% | 73% | -64% | -17% | +773% | +90% |
| AVGO | 2014-10-20 → 2026-12-31 | 12.2 | 2 | 46% | +6530% | +690% | 49% | -48% | +129% | +245% | +739% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 3 | 75% | +5097% | +1310% | 67% | -85% | +45% | +234% | +115% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 64% | +4069% | +1113% | 67% | -52% | -27% | +574% | +100% |
| AXON | 2013-08-20 → 2026-05-29 | 12.8 | 8 | 64% | +4028% | +121% | 21% | -60% | -44% | +114% | +34% |
| NVDA | 2017-05-16 → 2026-12-31 | 9.6 | 3 | 67% | +3894% | +203% | 30% | -66% | -14% | +210% | +266% |
| CSU.TO | 2012-01-24 → 2025-10-31 | 13.8 | 3 | 75% | +3464% | +1591% | 79% | -34% | +24% | +819% | +50% |
| NVMI.TA | 2016-05-11 → 2026-10-30 | 10.5 | 3 | 63% | +2671% | +137% | 26% | -52% | -10% | +139% | +243% |
| SMCI | 2014-06-11 → 2025-10-29 | 11.4 | 3 | 41% | +2226% | +389% | 50% | -85% | +10% | +158% | +150% |
| TDG | 2012-08-22 → 2025-11-28 | 13.3 | 3 | 51% | +2225% | +149% | 29% | -63% | -11% | +157% | +208% |
| MELI | 2012-03-23 → 2025-11-28 | 13.7 | 10 | 67% | +2089% | +211% | 37% | -69% | -23% | +233% | +14% |
| LOTB.BR | 2013-08-20 → 2026-12-31 | 13.4 | 4 | 47% | +1944% | +297% | 46% | -38% | +37% | +53% | +63% |
| URI | 2012-12-24 → 2025-12-31 | 13.0 | 2 | 44% | +1758% | +185% | 36% | -64% | +34% | +113% | +553% |
| PANW | 2014-02-07 → 2025-11-26 | 11.8 | 7 | 76% | +1591% | +387% | 56% | -48% | -23% | +204% | +26% |
| META | 2013-08-15 → 2026-04-30 | 12.7 | 8 | 62% | +1587% | +234% | 43% | -77% | -15% | +153% | +17% |
| ODFL | 2013-01-08 → 2023-12-12 | 10.9 | 2 | 35% | +1576% | +122% | 28% | -38% | +23% | +81% | +654% |
| FTAI | 2019-11-05 → 2026-11-30 | 7.1 | 2 | 32% | +1523% | -28% | -12% | -73% | -34% | +9% | +2151% |
| NOW | 2014-01-14 → 2025-10-31 | 11.8 | 6 | 77% | +1495% | +550% | 68% | -51% | -14% | +479% | +14% |
| TSLA | 2014-02-13 → 2023-02-28 | 9.0 | 3 | 45% | +1446% | -20% | -8% | -74% | -12% | -4% | +521% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 3 | 86% | +1437% | +855% | 83% | -64% | -10% | +996% | +30% |
| HEI | 2013-01-30 → 2026-03-31 | 13.2 | 5 | 23% | +1407% | -3% | -1% | -58% | -22% | +23% | +64% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 93% | +1331% | +650% | 76% | -48% | -14% | +663% | +39% |
| DPLM.L | 2012-02-01 → 2026-12-31 | 14.9 | 13 | 44% | +1310% | +9% | 3% | -48% | -19% | +46% | +17% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 70% | +1303% | +567% | 72% | -58% | -16% | +173% | +22% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 8 | 50% | +1265% | +250% | 48% | -53% | -7% | +134% | +18% |
| MPWR | 2014-12-09 → 2025-02-28 | 10.2 | 4 | 65% | +1250% | +47% | 15% | -46% | -31% | +183% | +93% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 2 | 75% | +1184% | +523% | 72% | -34% | +34% | +365% | +106% |
| 6857.T | 2020-06-25 → 2026-12-31 | 6.5 | 2 | 39% | +1172% | +243% | 48% | -55% | +57% | +118% | +270% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 3 | 87% | +1153% | +681% | 81% | -47% | -2% | +430% | +27% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 23% | +1130% | -25% | -12% | -56% | -26% | +7% | +237% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 53; median capture 44%, median share of time held 58%, median round trips 4, median re-buy price vs the previous exit +38.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -53% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-02-28 | 10.0 | 3 | 78% | +7825% | +2298% | 73% | -64% | -17% | +773% | +90% |
| AVGO | 2014-10-20 → 2026-12-31 | 12.2 | 2 | 42% | +6530% | +427% | 40% | -48% | +53% | +245% | +1158% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 4 | 70% | +5097% | +973% | 60% | -85% | +19% | +191% | +31% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 63% | +4069% | +937% | 63% | -52% | -27% | +406% | +25% |
| CSU.TO | 2012-01-24 → 2025-10-31 | 13.8 | 3 | 75% | +3464% | +1591% | 79% | -34% | +24% | +819% | +50% |
| NVDA | 2017-12-27 → 2026-12-31 | 9.0 | 3 | 59% | +2664% | +43% | 11% | -66% | -35% | +179% | +349% |
| AXON | 2014-01-14 → 2026-05-29 | 12.4 | 9 | 58% | +2383% | -32% | -12% | -60% | -44% | +114% | +51% |
| SMCI | 2014-06-11 → 2025-10-29 | 11.4 | 3 | 41% | +2226% | +389% | 50% | -85% | +10% | +158% | +150% |
| TDG | 2012-08-22 → 2025-11-28 | 13.3 | 3 | 39% | +2225% | +119% | 25% | -63% | -9% | +157% | +379% |
| MELI | 2012-03-23 → 2025-11-28 | 13.7 | 10 | 67% | +2089% | +211% | 37% | -69% | -23% | +233% | +14% |
| PANW | 2014-02-07 → 2025-05-30 | 11.3 | 9 | 58% | +1656% | +281% | 47% | -48% | -23% | +105% | +24% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 54% | +1626% | +151% | 32% | -77% | -20% | +153% | +17% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 5 | 22% | +1555% | +41% | 12% | -64% | -9% | +42% | +48% |
| FTAI | 2019-11-05 → 2026-11-30 | 7.1 | 2 | 32% | +1523% | -28% | -12% | -73% | -34% | +9% | +2151% |
| NOW | 2014-01-14 → 2025-10-31 | 11.8 | 6 | 77% | +1495% | +550% | 68% | -51% | -14% | +479% | +14% |
| TSLA | 2014-02-13 → 2023-02-28 | 9.0 | 3 | 45% | +1446% | -20% | -8% | -74% | -12% | -4% | +521% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 71% | +1437% | +517% | 67% | -64% | -10% | +290% | +55% |
| HEI | 2013-01-30 → 2026-03-31 | 13.2 | 5 | 22% | +1407% | +1% | 0% | -58% | -22% | +23% | +61% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 93% | +1331% | +650% | 76% | -48% | -14% | +663% | +39% |
| DPLM.L | 2012-02-01 → 2026-12-31 | 14.9 | 13 | 44% | +1310% | +9% | 3% | -48% | -19% | +46% | +17% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 70% | +1303% | +567% | 72% | -58% | -16% | +173% | +22% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 8 | 50% | +1265% | +250% | 48% | -53% | -7% | +134% | +18% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 2 | 75% | +1184% | +523% | 72% | -34% | +34% | +365% | +106% |
| ODFL | 2013-09-25 → 2023-06-30 | 9.8 | 2 | 27% | +1160% | +67% | 20% | -38% | +18% | +41% | +654% |
| NIBE-B.ST | 2012-09-18 → 2022-01-14 | 9.3 | 3 | 30% | +1159% | +86% | 25% | -40% | -16% | +110% | +162% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 5 | 81% | +1153% | +411% | 64% | -47% | -8% | +140% | +27% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 23% | +1130% | -25% | -12% | -56% | -26% | +7% | +237% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 63% | +931% | +291% | 58% | -68% | -2% | +68% | +38% |
| DIM.PA | 2015-02-18 → 2022-05-31 | 7.3 | 4 | 52% | +923% | +26% | 10% | -54% | -26% | +76% | +9% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 5 | 51% | +914% | +704% | 90% | -83% | -1% | +157% | +24% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 49; median capture 34%, median share of time held 47%, median round trips 5, median re-buy price vs the previous exit +26.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -53% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 57% | +9097% | +1129% | 55% | -64% | -11% | +382% | +35% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 3 | 31% | +6125% | +162% | 23% | -48% | -12% | +234% | +853% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 6 | 56% | +5097% | +2820% | 85% | -85% | -23% | +680% | +18% |
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 4 | 49% | +4705% | +894% | 59% | -30% | +5% | +429% | +13% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 11 | 44% | +3999% | +87% | 17% | -59% | -27% | +45% | +21% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 47% | +3634% | +31% | 7% | -66% | -27% | +125% | +134% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 40% | +2351% | +39% | 10% | -69% | -27% | +74% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 22% | +2059% | -36% | -14% | -73% | -34% | +34% | +1100% |
| TDG | 2012-08-22 → 2024-11-27 | 12.3 | 3 | 31% | +1898% | +120% | 26% | -63% | -6% | +127% | +326% |
| HEI | 2013-01-30 → 2025-10-31 | 12.8 | 3 | 11% | +1646% | +19% | 6% | -58% | -9% | +23% | +548% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| TSLA | 2014-02-13 → 2022-10-31 | 8.7 | 3 | 33% | +1610% | +4% | 1% | -61% | -5% | +13% | +507% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 59% | +1578% | +246% | 44% | -51% | -14% | +119% | +15% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 51% | +1456% | +199% | 40% | -48% | -23% | +105% | +26% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 64% | +1437% | +711% | 77% | -64% | -10% | +412% | +23% |
| XYZ | 2016-12-13 → 2021-11-30 | 5.0 | 3 | 69% | +1381% | +94% | 25% | -62% | -45% | +340% | +255% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 84% | +1331% | +340% | 56% | -48% | -14% | +328% | +50% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 9 | 48% | +1303% | +245% | 47% | -58% | -16% | +108% | +28% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 8 | 46% | +1265% | +247% | 48% | -53% | -7% | +133% | +18% |
| DPLM.L | 2012-02-01 → 2026-11-19 | 14.8 | 14 | 42% | +1252% | -9% | -4% | -48% | -19% | +17% | +17% |
| SMCI | 2014-06-11 → 2024-10-31 | 10.4 | 3 | 26% | +1185% | +222% | 46% | -75% | -4% | +158% | +121% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 6 | 46% | +1184% | +142% | 35% | -34% | -13% | +139% | +19% |
| DIM.PA | 2015-02-18 → 2022-01-31 | 7.0 | 4 | 36% | +1173% | +46% | 15% | -37% | -8% | +76% | +9% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 59% | +1153% | +329% | 58% | -47% | -10% | +85% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 19% | +1130% | +16% | 6% | -56% | -4% | +14% | +237% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 11 | 58% | +986% | +109% | 31% | -51% | -19% | +104% | +20% |
| ODFL | 2013-09-25 → 2023-05-09 | 9.6 | 2 | 19% | +962% | +58% | 19% | -38% | -0% | +59% | +571% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 36% | +914% | +312% | 61% | -83% | -1% | +91% | +36% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 49; median capture 34%, median share of time held 47%, median round trips 5, median re-buy price vs the previous exit +27.2% (100% of re-entries above the exit price), median worst stock drawdown in the span -53% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 56% | +9097% | +1146% | 56% | -64% | -11% | +389% | +35% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 3 | 31% | +6125% | +162% | 23% | -48% | -12% | +234% | +853% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 6 | 56% | +5097% | +2820% | 85% | -85% | -23% | +680% | +18% |
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 4 | 49% | +4705% | +894% | 59% | -30% | +5% | +429% | +13% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 11 | 42% | +3999% | +31% | 7% | -59% | -27% | +45% | +21% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 45% | +3634% | +69% | 15% | -66% | -16% | +125% | +99% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 24% | +3042% | +687% | 60% | -72% | +31% | +158% | +121% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 40% | +2351% | +39% | 10% | -69% | -27% | +74% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| TDG | 2012-08-22 → 2024-11-27 | 12.3 | 3 | 31% | +1898% | +120% | 26% | -63% | -6% | +127% | +326% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 29% | +1738% | +12% | 4% | -61% | -5% | +13% | +507% |
| HEI | 2013-01-30 → 2025-10-31 | 12.8 | 3 | 11% | +1646% | +19% | 6% | -58% | -9% | +23% | +548% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 59% | +1578% | +246% | 44% | -51% | -14% | +119% | +15% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 51% | +1456% | +199% | 40% | -48% | -23% | +105% | +26% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 59% | +1437% | +715% | 77% | -64% | -10% | +415% | +22% |
| XYZ | 2016-12-13 → 2021-11-30 | 5.0 | 4 | 63% | +1381% | +52% | 16% | -62% | -45% | +317% | +32% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 84% | +1331% | +351% | 57% | -48% | -14% | +339% | +50% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 9 | 48% | +1303% | +245% | 47% | -58% | -16% | +108% | +28% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 8 | 46% | +1265% | +247% | 48% | -53% | -7% | +133% | +18% |
| DPLM.L | 2012-02-01 → 2026-11-19 | 14.8 | 14 | 42% | +1252% | -9% | -4% | -48% | -19% | +17% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 6 | 46% | +1184% | +142% | 35% | -34% | -13% | +139% | +19% |
| DIM.PA | 2015-02-18 → 2022-01-31 | 7.0 | 4 | 36% | +1173% | +46% | 15% | -37% | -8% | +76% | +9% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 59% | +1153% | +329% | 58% | -47% | -10% | +85% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 19% | +1130% | +16% | 6% | -56% | -4% | +14% | +237% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 11 | 58% | +986% | +109% | 31% | -51% | -19% | +104% | +20% |
| ODFL | 2013-09-25 → 2023-05-09 | 9.6 | 2 | 19% | +962% | +58% | 19% | -38% | -0% | +59% | +571% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 36% | +914% | +312% | 61% | -83% | -1% | +91% | +36% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 50; median capture 33%, median share of time held 46%, median round trips 5, median re-buy price vs the previous exit +28.3% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 53% | +9097% | +936% | 52% | -64% | -11% | +307% | +35% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 3 | 31% | +6125% | +162% | 23% | -48% | -12% | +234% | +853% |
| NVDA | 2017-05-16 → 2026-11-05 | 9.5 | 5 | 50% | +5296% | +248% | 31% | -66% | -15% | +151% | +86% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 6 | 59% | +5097% | +3099% | 88% | -85% | -23% | +884% | +18% |
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 4 | 49% | +4705% | +894% | 59% | -30% | +5% | +429% | +13% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 7 | 50% | +4069% | +360% | 41% | -52% | -27% | +172% | +42% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 13 | 41% | +3999% | +29% | 7% | -59% | -27% | +47% | +17% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 22% | +3042% | +665% | 59% | -72% | +27% | +158% | +125% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 40% | +2351% | +47% | 12% | -69% | -27% | +75% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| TDG | 2012-08-22 → 2024-11-27 | 12.3 | 3 | 31% | +1898% | +120% | 26% | -63% | -6% | +127% | +326% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 29% | +1738% | +12% | 4% | -61% | -5% | +13% | +507% |
| HEI | 2013-01-30 → 2025-10-31 | 12.8 | 3 | 11% | +1646% | +19% | 6% | -58% | -9% | +23% | +548% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 10 | 53% | +1626% | +77% | 20% | -77% | -20% | +71% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +232% | 43% | -51% | -14% | +104% | +12% |
| XYZ | 2016-12-13 → 2021-10-05 | 4.8 | 4 | 55% | +1577% | +62% | 17% | -62% | -45% | +317% | +32% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 34% | +1506% | +84% | 22% | -33% | -7% | +76% | +9% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 54% | +1456% | +124% | 29% | -48% | -23% | +54% | +28% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 59% | +1437% | +715% | 77% | -64% | -10% | +415% | +22% |
| URI | 2012-12-24 → 2024-06-28 | 11.5 | 3 | 23% | +1365% | +132% | 31% | -64% | -9% | +101% | +210% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 84% | +1331% | +351% | 57% | -48% | -14% | +339% | +50% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 9 | 46% | +1303% | +281% | 51% | -58% | -16% | +108% | +20% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 9 | 45% | +1265% | +236% | 46% | -53% | -11% | +153% | +15% |
| DPLM.L | 2012-02-01 → 2026-11-19 | 14.8 | 14 | 41% | +1252% | -5% | -2% | -48% | -19% | +17% | +16% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 6 | 46% | +1184% | +142% | 35% | -34% | -13% | +139% | +19% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 19% | +1130% | +16% | 6% | -56% | -4% | +14% | +237% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 49% | +986% | +47% | 16% | -51% | -19% | +83% | +20% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 36% | +914% | +312% | 61% | -83% | -1% | +91% | +36% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 28, 2013: 45, 2014: 45, 2015: 61, 2016: 60, 2017: 64, 2018: 69, 2019: 62, 2020: 58, 2021: 80, 2022: 82, 2023: 42, 2024: 58, 2025: 70, 2026: 70. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AXON | 2013-07-31 | 2026-04-30 | 90 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| TDG | 2012-11-30 | 2025-10-31 | 83 | 2012, 2013, 2014, 2015, 2016, 2017, 2019, 2020, 2024, 2025 |
| MPWR | 2014-11-28 | 2025-01-31 | 81 | 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| NVDA | 2017-04-28 | 2026-11-30 | 80 | 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026 |
| ANET | 2017-07-31 | 2026-12-31 | 80 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| SHOP.TO | 2017-12-29 | 2026-10-30 | 76 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| CSU.TO | 2012-11-30 | 2025-09-30 | 75 | 2012, 2013, 2014, 2015, 2016, 2017, 2020, 2021, 2024, 2025 |
| 2382.HK | 2014-04-30 | 2022-01-31 | 74 | 2014, 2015, 2016, 2017, 2018, 2019, 2021, 2022 |
| URI | 2013-01-31 | 2025-11-28 | 73 | 2013, 2014, 2015, 2018, 2022, 2023, 2024, 2025 |
| MELI | 2017-07-31 | 2025-10-31 | 72 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| DXCM | 2014-02-28 | 2022-03-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| NFLX | 2014-04-30 | 2020-01-31 | 70 | 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| LOTB.BR | 2013-06-28 | 2025-03-31 | 70 | 2013, 2015, 2016, 2017, 2021, 2022, 2023, 2024, 2025 |
| AMZN | 2013-02-28 | 2021-06-30 | 68 | 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| AVGO | 2014-11-28 | 2026-12-31 | 68 | 2014, 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| ADBE | 2016-08-31 | 2021-12-31 | 65 | 2016, 2017, 2018, 2019, 2020, 2021 |
| CPRT | 2017-05-31 | 2024-11-29 | 63 | 2017, 2018, 2019, 2020, 2021, 2023, 2024 |
| GMAB.CO | 2014-01-31 | 2022-02-28 | 63 | 2014, 2015, 2016, 2017, 2018, 2021, 2022 |
| PANW | 2015-06-30 | 2025-08-29 | 63 | 2015, 2016, 2019, 2020, 2022, 2023, 2024, 2025 |
| NOW | 2015-04-30 | 2025-09-30 | 62 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| DOL.TO | 2013-02-28 | 2026-04-30 | 61 | 2013, 2014, 2016, 2017, 2018, 2023, 2024, 2025, 2026 |
| 0700.HK | 2014-01-31 | 2019-01-31 | 61 | 2014, 2015, 2016, 2017, 2018, 2019 |
| VEEV | 2017-02-28 | 2022-01-31 | 60 | 2017, 2018, 2019, 2020, 2021, 2022 |
| FTNT | 2012-11-30 | 2023-10-31 | 59 | 2012, 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2023 |
| EVO.ST | 2017-10-31 | 2022-08-31 | 59 | 2017, 2018, 2019, 2020, 2021, 2022 |
| META | 2015-01-30 | 2026-03-31 | 57 | 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| TSLA | 2013-11-29 | 2023-01-31 | 53 | 2013, 2014, 2015, 2016, 2020, 2021, 2022, 2023 |
| NVMI.TA | 2017-12-29 | 2026-09-30 | 52 | 2017, 2018, 2019, 2021, 2022, 2025, 2026 |
| PME.AX | 2021-04-30 | 2026-04-30 | 52 | 2021, 2022, 2023, 2024, 2025, 2026 |
| REGN | 2012-11-30 | 2024-03-29 | 51 | 2012, 2013, 2014, 2015, 2016, 2023, 2024 |
| ERF.PA | 2012-11-30 | 2022-05-31 | 51 | 2012, 2013, 2014, 2017, 2018, 2021, 2022 |
| ALL.AX | 2015-06-30 | 2025-10-31 | 50 | 2015, 2016, 2017, 2018, 2019, 2025 |
| NEM.DE | 2015-10-30 | 2020-11-30 | 50 | 2015, 2016, 2017, 2018, 2019, 2020 |
| FIX | 2023-02-28 | 2026-12-31 | 47 | 2023, 2024, 2025, 2026 |
| SAF.PA | 2014-04-30 | 2026-04-30 | 47 | 2014, 2018, 2019, 2020, 2024, 2025, 2026 |
| KLAC | 2012-11-30 | 2023-09-29 | 46 | 2012, 2017, 2018, 2020, 2021, 2022, 2023 |
| NTRA | 2021-01-29 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| ISRG | 2012-11-30 | 2025-08-29 | 44 | 2012, 2013, 2017, 2018, 2019, 2020, 2024, 2025 |
| ODFL | 2012-11-30 | 2023-10-31 | 43 | 2012, 2013, 2014, 2015, 2022, 2023 |
| LIFCO-B.ST | 2017-06-30 | 2022-08-31 | 43 | 2017, 2019, 2020, 2021, 2022 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 19, 2013: 31, 2014: 35, 2015: 51, 2016: 49, 2017: 44, 2018: 43, 2019: 45, 2020: 40, 2021: 57, 2022: 53, 2023: 23, 2024: 35, 2025: 48, 2026: 47. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| CSU.TO | 2012-11-30 | 2025-09-30 | 75 | 2012, 2013, 2014, 2015, 2016, 2017, 2020, 2021, 2024, 2025 |
| 2382.HK | 2014-04-30 | 2022-01-31 | 74 | 2014, 2015, 2016, 2017, 2018, 2019, 2021, 2022 |
| AXON | 2014-11-28 | 2026-04-30 | 74 | 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| MELI | 2017-07-31 | 2025-10-31 | 72 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| DXCM | 2014-02-28 | 2022-03-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| NFLX | 2014-04-30 | 2020-01-31 | 70 | 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| AMZN | 2013-02-28 | 2021-06-30 | 68 | 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| SHOP.TO | 2018-10-31 | 2026-10-30 | 66 | 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| ANET | 2017-07-31 | 2026-12-31 | 64 | 2017, 2018, 2019, 2024, 2025, 2026 |
| LOTB.BR | 2016-03-31 | 2025-03-31 | 63 | 2016, 2017, 2021, 2022, 2023, 2024, 2025 |
| NVDA | 2017-07-31 | 2026-11-30 | 63 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| TDG | 2012-11-30 | 2025-10-31 | 60 | 2012, 2013, 2014, 2015, 2016, 2017, 2025 |
| NOW | 2015-07-31 | 2025-09-30 | 59 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| AVGO | 2015-04-30 | 2026-12-31 | 57 | 2015, 2016, 2017, 2018, 2025, 2026 |
| VEEV | 2017-05-31 | 2022-01-31 | 57 | 2017, 2018, 2019, 2020, 2021, 2022 |
| TSLA | 2013-11-29 | 2023-01-31 | 53 | 2013, 2014, 2015, 2016, 2020, 2021, 2022, 2023 |
| MPWR | 2015-06-30 | 2022-11-30 | 53 | 2015, 2016, 2017, 2018, 2021, 2022 |
| PME.AX | 2021-04-30 | 2026-04-30 | 52 | 2021, 2022, 2023, 2024, 2025, 2026 |
| ERF.PA | 2012-11-30 | 2022-05-31 | 51 | 2012, 2013, 2014, 2017, 2018, 2021, 2022 |
| FTNT | 2015-11-30 | 2023-10-31 | 50 | 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| EVO.ST | 2018-07-31 | 2022-08-31 | 50 | 2018, 2019, 2020, 2021, 2022 |
| FIX | 2023-02-28 | 2026-12-31 | 47 | 2023, 2024, 2025, 2026 |
| 0700.HK | 2015-04-30 | 2019-01-31 | 46 | 2015, 2016, 2017, 2018, 2019 |
| NTRA | 2021-01-29 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| ADBE | 2018-02-28 | 2021-08-31 | 43 | 2018, 2019, 2020, 2021 |
| FTAI | 2018-06-29 | 2026-10-30 | 41 | 2018, 2024, 2025, 2026 |
| REGN | 2012-12-31 | 2016-03-31 | 40 | 2012, 2013, 2014, 2015, 2016 |
| XYZ | 2018-10-31 | 2022-05-31 | 39 | 2018, 2019, 2020, 2021, 2022 |
| TEAM | 2018-12-31 | 2022-02-28 | 39 | 2018, 2019, 2020, 2021, 2022 |
| INCY | 2014-04-30 | 2026-12-31 | 38 | 2014, 2015, 2016, 2017, 2026 |
| PGHN.SW | 2016-05-31 | 2022-03-31 | 38 | 2016, 2017, 2018, 2021, 2022 |
| CCL-B.TO | 2014-11-28 | 2017-11-30 | 37 | 2014, 2015, 2016, 2017 |
| TWLO | 2019-04-30 | 2022-04-29 | 37 | 2019, 2020, 2021, 2022 |
| SMCI | 2015-02-27 | 2025-08-29 | 36 | 2015, 2016, 2024, 2025 |
| DOL.TO | 2013-07-31 | 2024-05-31 | 36 | 2013, 2014, 2016, 2017, 2023, 2024 |
| PANW | 2015-11-30 | 2025-04-30 | 36 | 2015, 2016, 2019, 2020, 2022, 2023, 2024, 2025 |
| HTHT | 2016-11-30 | 2019-09-30 | 35 | 2016, 2017, 2018, 2019 |
| CNC | 2012-11-30 | 2016-12-30 | 34 | 2012, 2013, 2015, 2016 |
| MC.PA | 2018-03-30 | 2023-08-31 | 32 | 2018, 2019, 2020, 2023 |
| ALL.AX | 2017-01-31 | 2025-10-31 | 31 | 2017, 2018, 2019, 2025 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 10, 2013: 21, 2014: 20, 2015: 21, 2016: 22, 2017: 21, 2018: 21, 2019: 16, 2020: 17, 2021: 15, 2022: 22, 2023: 21, 2024: 19, 2025: 21, 2026: 17. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| 2382.HK | 2014-04-30 | 2018-11-30 | 45 | 2014, 2015, 2016, 2017, 2018 |
| DXCM | 2014-02-28 | 2020-09-30 | 41 | 2014, 2015, 2016, 2019, 2020 |
| TSLA | 2013-11-29 | 2022-09-30 | 39 | 2013, 2014, 2015, 2020, 2021, 2022 |
| FIX | 2023-02-28 | 2026-12-31 | 38 | 2023, 2024, 2025, 2026 |
| SHOP.TO | 2018-10-31 | 2021-11-30 | 38 | 2018, 2019, 2020, 2021 |
| NVDA | 2017-07-31 | 2025-09-30 | 37 | 2017, 2018, 2021, 2022, 2024, 2025 |
| NFLX | 2014-04-30 | 2019-04-30 | 32 | 2014, 2015, 2016, 2017, 2018, 2019 |
| CSU.TO | 2012-11-30 | 2016-05-31 | 31 | 2012, 2013, 2014, 2015, 2016 |
| AXON | 2014-12-31 | 2025-06-30 | 29 | 2014, 2015, 2019, 2020, 2024, 2025 |
| HTHT | 2016-11-30 | 2019-03-29 | 28 | 2016, 2017, 2018, 2019 |
| ANET | 2017-08-31 | 2024-12-31 | 27 | 2017, 2018, 2024 |
| EVO.ST | 2018-07-31 | 2022-02-28 | 27 | 2018, 2020, 2021, 2022 |
| VEEV | 2017-05-31 | 2020-07-31 | 25 | 2017, 2018, 2019, 2020 |
| PLTR | 2024-10-31 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| FTNT | 2019-11-29 | 2023-06-30 | 23 | 2019, 2020, 2021, 2022, 2023 |
| FTAI | 2024-01-31 | 2026-02-27 | 23 | 2024, 2025, 2026 |
| MELI | 2017-07-31 | 2021-02-26 | 21 | 2017, 2018, 2019, 2020, 2021 |
| REA.AX | 2013-01-31 | 2014-08-29 | 20 | 2013, 2014 |
| TWLO | 2019-04-30 | 2020-11-30 | 20 | 2019, 2020 |
| PME.AX | 2022-06-30 | 2025-08-29 | 19 | 2022, 2023, 2024, 2025 |
| TEAM | 2018-12-31 | 2020-05-29 | 18 | 2018, 2019, 2020 |
| XYZ | 2018-10-31 | 2021-10-29 | 18 | 2018, 2019, 2021 |
| CRDO | 2025-05-30 | 2026-10-30 | 18 | 2025, 2026 |
| REGN | 2012-12-31 | 2015-01-30 | 18 | 2012, 2013, 2014, 2015 |
| AVGO | 2015-04-30 | 2016-09-30 | 18 | 2015, 2016 |
| ERF.PA | 2012-11-30 | 2014-03-31 | 17 | 2012, 2013, 2014 |
| SMCI | 2015-02-27 | 2025-03-31 | 17 | 2015, 2016, 2024, 2025 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| INCY | 2014-08-29 | 2015-11-30 | 16 | 2014, 2015 |
| LOTB.BR | 2016-08-31 | 2024-02-29 | 15 | 2016, 2017, 2022, 2023, 2024 |
| AMZN | 2016-04-29 | 2018-08-31 | 15 | 2016, 2017, 2018 |
| GMAB.CO | 2015-05-29 | 2017-09-29 | 15 | 2015, 2016, 2017 |
| INSM | 2025-01-31 | 2026-04-30 | 15 | 2025, 2026 |
| TFII.TO | 2013-01-31 | 2023-03-31 | 15 | 2013, 2022, 2023 |
| CVNA | 2020-08-31 | 2022-02-28 | 14 | 2020, 2021, 2022 |
| CCL-B.TO | 2014-11-28 | 2017-04-28 | 14 | 2014, 2015, 2016, 2017 |
| WTC.AX | 2022-05-31 | 2023-07-31 | 14 | 2022, 2023 |
| SE | 2020-12-31 | 2022-01-31 | 14 | 2020, 2021, 2022 |
| ILMN | 2014-04-30 | 2015-08-31 | 14 | 2014, 2015 |
| ASM.AS | 2020-03-31 | 2021-04-30 | 13 | 2020, 2021 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 10, 2013: 21, 2014: 20, 2015: 21, 2016: 22, 2017: 21, 2018: 21, 2019: 16, 2020: 17, 2021: 15, 2022: 22, 2023: 21, 2024: 19, 2025: 21, 2026: 17. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| 2382.HK | 2014-04-30 | 2018-11-30 | 45 | 2014, 2015, 2016, 2017, 2018 |
| DXCM | 2014-02-28 | 2020-09-30 | 41 | 2014, 2015, 2016, 2019, 2020 |
| TSLA | 2013-11-29 | 2022-09-30 | 39 | 2013, 2014, 2015, 2020, 2021, 2022 |
| FIX | 2023-02-28 | 2026-12-31 | 38 | 2023, 2024, 2025, 2026 |
| SHOP.TO | 2018-10-31 | 2021-11-30 | 38 | 2018, 2019, 2020, 2021 |
| NVDA | 2017-07-31 | 2025-09-30 | 37 | 2017, 2018, 2021, 2022, 2024, 2025 |
| NFLX | 2014-04-30 | 2019-04-30 | 32 | 2014, 2015, 2016, 2017, 2018, 2019 |
| CSU.TO | 2012-11-30 | 2016-05-31 | 31 | 2012, 2013, 2014, 2015, 2016 |
| AXON | 2014-12-31 | 2025-06-30 | 29 | 2014, 2015, 2019, 2020, 2024, 2025 |
| HTHT | 2016-11-30 | 2019-03-29 | 28 | 2016, 2017, 2018, 2019 |
| ANET | 2017-08-31 | 2024-12-31 | 27 | 2017, 2018, 2024 |
| EVO.ST | 2018-07-31 | 2022-02-28 | 27 | 2018, 2020, 2021, 2022 |
| VEEV | 2017-05-31 | 2020-07-31 | 25 | 2017, 2018, 2019, 2020 |
| PLTR | 2024-10-31 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| FTNT | 2019-11-29 | 2023-06-30 | 23 | 2019, 2020, 2021, 2022, 2023 |
| FTAI | 2024-01-31 | 2026-02-27 | 23 | 2024, 2025, 2026 |
| MELI | 2017-07-31 | 2021-02-26 | 21 | 2017, 2018, 2019, 2020, 2021 |
| REA.AX | 2013-01-31 | 2014-08-29 | 20 | 2013, 2014 |
| TWLO | 2019-04-30 | 2020-11-30 | 20 | 2019, 2020 |
| PME.AX | 2022-06-30 | 2025-08-29 | 19 | 2022, 2023, 2024, 2025 |
| TEAM | 2018-12-31 | 2020-05-29 | 18 | 2018, 2019, 2020 |
| XYZ | 2018-10-31 | 2021-10-29 | 18 | 2018, 2019, 2021 |
| CRDO | 2025-05-30 | 2026-10-30 | 18 | 2025, 2026 |
| REGN | 2012-12-31 | 2015-01-30 | 18 | 2012, 2013, 2014, 2015 |
| AVGO | 2015-04-30 | 2016-09-30 | 18 | 2015, 2016 |
| ERF.PA | 2012-11-30 | 2014-03-31 | 17 | 2012, 2013, 2014 |
| SMCI | 2015-02-27 | 2025-03-31 | 17 | 2015, 2016, 2024, 2025 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| INCY | 2014-08-29 | 2015-11-30 | 16 | 2014, 2015 |
| LOTB.BR | 2016-08-31 | 2024-02-29 | 15 | 2016, 2017, 2022, 2023, 2024 |
| AMZN | 2016-04-29 | 2018-08-31 | 15 | 2016, 2017, 2018 |
| GMAB.CO | 2015-05-29 | 2017-09-29 | 15 | 2015, 2016, 2017 |
| INSM | 2025-01-31 | 2026-04-30 | 15 | 2025, 2026 |
| TFII.TO | 2013-01-31 | 2023-03-31 | 15 | 2013, 2022, 2023 |
| CVNA | 2020-08-31 | 2022-02-28 | 14 | 2020, 2021, 2022 |
| CCL-B.TO | 2014-11-28 | 2017-04-28 | 14 | 2014, 2015, 2016, 2017 |
| WTC.AX | 2022-05-31 | 2023-07-31 | 14 | 2022, 2023 |
| SE | 2020-12-31 | 2022-01-31 | 14 | 2020, 2021, 2022 |
| ILMN | 2014-04-30 | 2015-08-31 | 14 | 2014, 2015 |
| ASM.AS | 2020-03-31 | 2021-04-30 | 13 | 2020, 2021 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 9, 2013: 18, 2014: 20, 2015: 21, 2016: 19, 2017: 22, 2018: 19, 2019: 17, 2020: 17, 2021: 19, 2022: 29, 2023: 26, 2024: 23, 2025: 18, 2026: 18. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NVDA | 2017-04-28 | 2025-03-31 | 48 | 2017, 2018, 2021, 2022, 2023, 2024, 2025 |
| SHOP.TO | 2017-12-29 | 2021-11-30 | 47 | 2017, 2018, 2019, 2020, 2021 |
| ANET | 2017-08-31 | 2024-07-31 | 39 | 2017, 2018, 2022, 2023, 2024 |
| TSLA | 2013-11-29 | 2022-09-30 | 39 | 2013, 2014, 2015, 2020, 2021, 2022 |
| DXCM | 2014-02-28 | 2020-09-30 | 38 | 2014, 2015, 2016, 2019, 2020 |
| GMAB.CO | 2014-01-31 | 2017-09-29 | 37 | 2014, 2015, 2016, 2017 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 37 | 2014, 2015, 2016, 2017, 2018 |
| FIX | 2023-02-28 | 2026-11-30 | 33 | 2023, 2024, 2025, 2026 |
| HTHT | 2016-11-30 | 2019-03-29 | 27 | 2016, 2017, 2018, 2019 |
| EVO.ST | 2017-10-31 | 2022-01-31 | 27 | 2017, 2018, 2020, 2021, 2022 |
| AXON | 2013-08-30 | 2024-05-31 | 27 | 2013, 2014, 2015, 2019, 2020, 2024 |
| NFLX | 2014-04-30 | 2019-03-29 | 27 | 2014, 2015, 2016, 2017, 2018, 2019 |
| PANW | 2015-06-30 | 2023-12-29 | 26 | 2015, 2016, 2022, 2023 |
| PLTR | 2024-10-31 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| AVGO | 2014-11-28 | 2024-12-31 | 23 | 2014, 2015, 2016, 2024 |
| FTAI | 2023-12-29 | 2026-02-27 | 23 | 2023, 2024, 2025, 2026 |
| PNDORA.CO | 2014-03-31 | 2016-05-31 | 22 | 2014, 2015, 2016 |
| TEAM | 2018-08-31 | 2020-05-29 | 21 | 2018, 2019, 2020 |
| APP | 2024-11-29 | 2026-07-31 | 21 | 2024, 2025, 2026 |
| WTC.AX | 2018-11-30 | 2023-07-31 | 20 | 2018, 2019, 2022, 2023 |
| TWLO | 2019-04-30 | 2020-11-30 | 20 | 2019, 2020 |
| CRDO | 2025-02-28 | 2026-10-30 | 19 | 2025, 2026 |
| NEM.DE | 2015-10-30 | 2017-05-31 | 18 | 2015, 2016, 2017 |
| FTNT | 2018-11-30 | 2023-03-31 | 18 | 2018, 2019, 2022, 2023 |
| URI | 2013-03-29 | 2024-05-31 | 17 | 2013, 2014, 2023, 2024 |
| ALL.AX | 2016-06-30 | 2017-10-31 | 17 | 2016, 2017 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| GILD | 2013-04-30 | 2014-10-31 | 17 | 2013, 2014 |
| ERF.PA | 2012-11-30 | 2014-02-28 | 16 | 2012, 2013, 2014 |
| REGN | 2012-11-30 | 2023-09-29 | 16 | 2012, 2013, 2014, 2023 |
| MELI | 2017-07-31 | 2021-01-29 | 16 | 2017, 2018, 2019, 2020, 2021 |
| REA.AX | 2013-01-31 | 2014-05-30 | 16 | 2013, 2014 |
| SE | 2020-12-31 | 2025-08-29 | 15 | 2020, 2021, 2022, 2025 |
| ULTA | 2012-11-30 | 2023-04-28 | 15 | 2012, 2013, 2016, 2017, 2022, 2023 |
| VEEV | 2017-05-31 | 2020-06-30 | 15 | 2017, 2018, 2019, 2020 |
| INSM | 2025-02-28 | 2026-04-30 | 14 | 2025, 2026 |
| CSU.TO | 2012-11-30 | 2015-10-30 | 13 | 2012, 2013, 2014, 2015 |
| 6857.T | 2020-01-31 | 2026-12-31 | 13 | 2020, 2021, 2025, 2026 |
| INCY | 2014-09-30 | 2015-09-30 | 13 | 2014, 2015 |
| NOVO-B.CO | 2023-04-28 | 2024-04-30 | 13 | 2023, 2024 |

**Stock-level V-shape channel** (the storm rule's credit gate — HY OAS +1.5 points since the index peak, then 5% under its 1-month high — with each stock's own confirmation, stop and exit; a fall of 25%+ from the stock's own peak; one trade per stock per episode). Leverage variants: 1x all; 2x on the list's quality top quartile; 2x all; 3x top quartile; 3x top quartile + 2x rest; stop-sized (3x if the stop is within 5%, else 2x).

Episodes for G15.Q75.G67 (names on the list at entry; returns unlevered, per trade):

| Episode (index peak) | Trades | via third / double bottom | Median fall | Median stop gap | Win rate | Avg return | Median return | Stopped | Exit at peak | Kept on at 1x after | Top-quartile names | Median days |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018-08-29 | 26 | 16 / 10 | 38% | 5.6% | 58% | +14.7% | +16.4% | 11 | 13 | 9 | 5 | 68 |
| 2020-02-19 | 44 | 36 / 8 | 38% | 5.6% | 59% | +19.6% | +22.2% | 18 | 25 | 15 | 11 | 22 |
| 2025-02-19 | 38 | 26 / 12 | 42% | 5.0% | 47% | +19.9% | -1.6% | 20 | 17 | 13 | 8 | 44 |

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
| 2018-08-29 | SOBI.ST | 29.85 (2018-08-29) | 18.60 (2018-11-13) | 38% | third | 2019-01-08, 23.40 | 4.5% | 2019-02-07, 21.45 | stop | -8.3% | yes | 2x |
| 2018-08-29 | WTC.AX | 17.07 (2018-08-23) | 10.78 (2018-11-13) | 37% | db | 2019-01-08, 12.60 | 14.1% | 2019-06-06, 17.99 | peak | +42.7% | yes | 2x |
| 2018-08-29 | EVO.ST | 16.16 (2018-07-24) | 10.95 (2018-12-27) | 32% | db | 2019-01-09, 12.37 | 9.0% | 2019-04-11, 16.29 | peak | +31.7% |  | 1x |
| 2018-08-29 | MONC.MI | 44.14 (2018-06-14) | 27.08 (2018-12-17) | 39% | db | 2019-01-09, 31.84 | 12.4% | 2020-01-09, 40.98 | time | +28.7% |  | 1x |
| 2018-08-29 | 0700.HK | 53.12 (2018-01-23) | 28.20 (2018-10-30) | 47% | third | 2019-01-10, 36.82 | 0.8% | 2019-01-14, 36.00 | stop | -2.2% |  | 1x |
| 2018-08-29 | STMN.SW | 76.99 (2018-08-14) | 56.56 (2019-01-03) | 27% | third | 2019-01-14, 64.05 | 1.1% | 2019-03-15, 77.33 | peak | +20.7% |  | 1x |
| 2018-08-29 | REA.AX | 62.67 (2018-06-25) | 45.07 (2018-10-25) | 28% | db | 2019-01-16, 49.61 | 6.8% | 2019-07-01, 63.01 | peak | +27.0% |  | 1x |
| 2018-08-29 | SCHW | 52.95 (2018-05-22) | 34.17 (2018-12-24) | 35% | third | 2019-01-17, 41.91 | 3.5% | 2019-02-07, 40.36 | stop | -3.7% |  | 1x |
| 2018-08-29 | P | 26.56 (2018-08-24) | 14.80 (2018-12-24) | 44% | db | 2019-01-18, 17.77 | 13.2% | 2019-06-27, 15.35 | stop | -13.6% |  | 1x |
| 2018-08-29 | CVNA | 12.61 (2018-08-29) | 5.97 (2018-12-21) | 53% | db | 2019-01-24, 7.68 | 21.4% | 2019-04-11, 12.71 | peak | +65.5% |  | 1x |
| 2018-08-29 | 000660.KS | 78.79 (2018-05-23) | 46.13 (2018-12-20) | 41% | db | 2019-01-24, 57.06 | 17.9% | 2020-01-13, 79.97 | peak | +40.1% | yes | 2x |
| 2018-08-29 | RMS.PA | 660.65 (2018-05-22) | 492.58 (2019-01-03) | 25% | third | 2019-01-31, 565.04 | 2.9% | 2019-06-11, 661.20 | peak | +17.0% | yes | 2x |
| 2018-08-29 | META | 215.27 (2018-07-25) | 122.79 (2018-12-24) | 43% | third | 2019-02-01, 164.01 | 6.3% | 2020-01-09, 216.06 | peak | +31.7% |  | 1x |
| 2018-08-29 | BIM.PA | 90.95 (2018-06-14) | 56.52 (2019-01-03) | 38% | third | 2019-02-06, 68.25 | 0.4% | 2019-02-07, 67.99 | stop | -0.4% |  | 1x |
| 2018-08-29 | ALL.AX | 21.56 (2018-07-30) | 13.19 (2018-12-24) | 39% | third | 2019-02-07, 16.07 | 0.5% | 2019-02-08, 15.59 | stop | -3.0% |  | 1x |
| 2018-08-29 | ANET | 19.29 (2018-08-24) | 11.81 (2018-12-24) | 39% | third | 2019-02-12, 14.90 | 4.0% | 2019-03-21, 19.69 | peak | +32.1% |  | 1x |
| 2018-08-29 | IPN.PA | 159.48 (2018-08-29) | 110.97 (2019-02-12) | 30% | third | 2019-02-19, 128.88 | 1.4% | 2019-02-25, 118.99 | stop | -7.7% | yes | 2x |
| 2018-08-29 | 2382.HK | 20.59 (2018-06-12) | 7.32 (2019-01-03) | 64% | third | 2019-04-05, 11.86 | 1.0% | 2019-04-16, 11.73 | stop | -1.0% |  | 1x |
| 2018-08-29 | PAH3.DE | 66.42 (2018-01-16) | 40.16 (2019-01-03) | 40% | third | 2019-04-17, 50.58 | 3.3% | 2019-04-25, 48.82 | stop | -3.5% |  | 1x |
| 2020-02-19 | PDD | 43.53 (2019-11-05) | 31.77 (2020-03-18) | 27% | third | 2020-03-25, 37.26 | 4.2% | 2020-03-27, 35.32 | stop | -5.2% |  | 1x |
| 2020-02-19 | RMS.PA | 764.07 (2020-01-17) | 547.97 (2020-03-18) | 28% | third | 2020-03-25, 671.68 | 7.7% | 2020-04-01, 618.53 | stop | -7.9% |  | 1x |
| 2020-02-19 | MDB | 180.09 (2020-02-19) | 98.97 (2020-03-16) | 45% | third | 2020-03-25, 134.30 | 6.2% | 2020-04-02, 125.08 | stop | -6.9% |  | 1x |
| 2020-02-19 | FTNT | 24.27 (2020-02-06) | 15.14 (2020-03-16) | 38% | third | 2020-03-25, 19.39 | 6.2% | 2020-05-07, 27.02 | peak | +39.4% | yes | 2x |
| 2020-02-19 | ZS | 88.21 (2019-07-26) | 39.50 (2020-03-12) | 55% | third | 2020-03-25, 59.13 | 5.7% | 2020-05-29, 98.09 | peak | +65.9% |  | 1x |
| 2020-02-19 | 2382.HK | 17.69 (2020-01-13) | 11.23 (2020-03-18) | 37% | db | 2020-03-25, 13.32 | 12.7% | 2020-07-09, 18.07 | peak | +35.7% |  | 1x |
| 2020-02-19 | MONC.MI | 42.67 (2020-01-16) | 26.25 (2020-03-12) | 38% | db | 2020-03-25, 33.02 | 19.6% | 2020-11-11, 42.90 | peak | +29.9% | yes | 2x |
| 2020-02-19 | CVNA | 21.36 (2020-02-19) | 5.87 (2020-03-20) | 73% | third | 2020-03-26, 11.31 | 2.5% | 2020-03-27, 9.81 | stop | -13.3% |  | 1x |
| 2020-02-19 | ADSK | 210.76 (2020-02-19) | 136.00 (2020-03-12) | 35% | db | 2020-03-26, 160.88 | 11.8% | 2020-03-27, 141.57 | stop | -12.0% | yes | 2x |
| 2020-02-19 | MC.PA | 430.36 (2020-01-17) | 279.10 (2020-03-18) | 35% | third | 2020-03-26, 348.50 | 5.4% | 2020-03-31, 328.50 | stop | -5.7% | yes | 2x |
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
| 2020-02-19 | GMAB.CO | 242.38 (2020-02-11) | 171.59 (2020-03-16) | 29% | third | 2020-03-31, 203.39 | 4.0% | 2020-05-01, 245.20 | peak | +20.6% |  | 1x |
| 2020-02-19 | NTRA | 40.40 (2019-11-19) | 17.27 (2020-03-18) | 57% | third | 2020-03-31, 29.86 | 16.3% | 2020-05-07, 43.51 | peak | +45.7% |  | 1x |
| 2020-02-19 | 3690.HK | 14.67 (2020-01-15) | 9.33 (2020-03-19) | 36% | third | 2020-03-31, 12.08 | 8.0% | 2020-05-13, 15.24 | peak | +26.2% |  | 1x |
| 2020-02-19 | CSL.AX | 205.89 (2020-02-19) | 140.95 (2020-03-20) | 32% | third | 2020-03-31, 165.82 | 1.9% | 2020-11-16, 209.20 | peak | +26.2% |  | 1x |
| 2020-02-19 | GOOGL | 75.47 (2020-02-19) | 52.17 (2020-03-23) | 31% | db | 2020-04-06, 58.56 | 7.6% | 2020-07-10, 76.17 | peak | +30.1% |  | 1x |
| 2020-02-19 | PGHN.SW | 755.96 (2020-02-19) | 447.55 (2020-03-23) | 41% | third | 2020-04-08, 570.20 | 3.5% | 2020-07-13, 761.33 | peak | +33.5% | yes | 2x |
| 2020-02-19 | WDAY | 224.30 (2019-07-11) | 113.87 (2020-03-18) | 49% | db | 2020-04-08, 142.11 | 18.3% | 2020-08-28, 243.88 | peak | +71.6% |  | 1x |
| 2020-02-19 | META | 220.94 (2020-01-29) | 144.51 (2020-03-16) | 35% | third | 2020-04-09, 173.40 | 2.0% | 2020-04-21, 169.05 | stop | -2.5% |  | 1x |
| 2020-02-19 | STMN.SW | 99.89 (2020-01-22) | 54.38 (2020-03-19) | 46% | third | 2020-04-09, 74.26 | 6.3% | 2020-05-04, 69.38 | stop | -6.6% |  | 1x |
| 2020-02-19 | XYZ | 85.24 (2020-02-19) | 38.09 (2020-03-20) | 55% | third | 2020-04-09, 59.21 | 9.1% | 2020-06-02, 88.00 | peak | +48.6% |  | 1x |
| 2020-02-19 | CRM | 188.73 (2020-02-19) | 121.63 (2020-03-16) | 36% | third | 2020-04-09, 151.23 | 4.8% | 2020-07-06, 193.47 | peak | +27.9% |  | 1x |
| 2020-02-19 | ALL.AX | 23.20 (2020-01-17) | 8.07 (2020-03-23) | 65% | third | 2020-04-15, 14.02 | 6.5% | 2020-04-16, 12.90 | stop | -8.0% |  | 1x |
| 2020-02-19 | NOW | 71.54 (2020-02-19) | 49.91 (2020-04-03) | 30% | third | 2020-04-15, 59.18 | 3.5% | 2020-05-05, 74.13 | peak | +25.3% | yes | 2x |
| 2020-02-19 | SOBI.ST | 23.95 (2019-04-04) | 12.72 (2020-03-23) | 47% | third | 2020-04-15, 16.87 | 2.4% | 2020-09-17, 24.19 | peak | +43.4% |  | 1x |
| 2020-02-19 | INSM | 33.98 (2020-02-05) | 13.63 (2020-03-23) | 60% | db | 2020-04-17, 19.33 | 27.0% | 2020-09-16, 34.50 | peak | +78.5% |  | 1x |
| 2020-02-19 | P | 23.38 (2019-04-03) | 8.76 (2020-03-18) | 63% | third | 2020-04-27, 14.24 | 4.3% | 2020-05-01, 13.37 | stop | -6.1% |  | 1x |
| 2020-02-19 | WTC.AX | 25.83 (2019-09-09) | 5.99 (2020-03-19) | 77% | third | 2020-05-08, 12.74 | 1.1% | 2020-05-12, 12.37 | stop | -2.9% |  | 1x |
| 2020-02-19 | KRX.IR | 65.11 (2020-02-19) | 41.38 (2020-03-19) | 36% | third | 2020-05-08, 51.48 | 4.2% | 2020-07-06, 65.19 | peak | +26.6% |  | 1x |
| 2020-02-19 | FUTU | 17.90 (2019-04-01) | 8.02 (2020-03-23) | 55% | third | 2020-05-11, 11.83 | 4.3% | 2020-06-02, 18.22 | peak | +54.1% |  | 1x |
| 2020-02-19 | EL.PA | 141.09 (2020-01-17) | 90.51 (2020-04-01) | 36% | third | 2020-05-12, 107.44 | 0.1% | 2020-05-13, 103.20 | stop | -3.9% |  | 1x |
| 2020-02-19 | IPN.PA | 130.92 (2019-03-19) | 37.46 (2020-03-18) | 71% | third | 2020-05-21, 69.37 | 1.1% | 2021-05-21, 97.20 | time | +40.1% | yes | 2x |
| 2025-02-19 | CRWD | 113.84 (2025-02-18) | 77.21 (2025-03-10) | 32% | third | 2025-04-11, 94.47 | 5.3% | 2025-05-23, 113.90 | peak | +20.6% |  | 1x |
| 2025-02-19 | AXON | 710.01 (2025-02-18) | 496.65 (2025-02-25) | 30% | third | 2025-04-14, 574.83 | 1.2% | 2025-04-17, 559.53 | stop | -2.7% |  | 1x |
| 2025-02-19 | NTRA | 177.00 (2025-02-05) | 132.23 (2025-04-08) | 25% | third | 2025-04-14, 148.45 | 0.9% | 2025-04-21, 142.23 | stop | -4.2% |  | 1x |
| 2025-02-19 | PLTR | 124.62 (2025-02-18) | 74.01 (2025-04-04) | 41% | third | 2025-04-15, 98.40 | 7.6% | 2025-04-21, 90.80 | stop | -7.7% | yes | 2x |
| 2025-02-19 | ZS | 242.49 (2024-02-27) | 174.67 (2025-04-04) | 28% | third | 2025-04-15, 204.64 | 3.6% | 2025-04-21, 193.70 | stop | -5.3% |  | 1x |
| 2025-02-19 | ADYEN.AS | 1935.60 (2025-02-18) | 1355.27 (2025-04-07) | 30% | third | 2025-04-15, 1641.30 | 5.6% | 2025-06-05, 1947.69 | peak | +18.7% |  | 1x |
| 2025-02-19 | RBLX | 75.47 (2025-02-05) | 51.22 (2025-04-08) | 32% | third | 2025-04-21, 59.91 | 1.0% | 2025-05-13, 77.02 | peak | +28.6% |  | 1x |
| 2025-02-19 | GRAB | 5.67 (2024-11-21) | 3.48 (2025-04-07) | 39% | third | 2025-04-23, 4.38 | 3.9% | 2025-09-12, 6.00 | peak | +37.0% |  | 1x |
| 2025-02-19 | CVC.AS | 22.83 (2024-12-02) | 14.26 (2025-04-07) | 38% | db | 2025-04-23, 16.58 | 12.4% | 2026-02-11, 14.50 | stop | -12.6% |  | 1x |
| 2025-02-19 | HOOD | 65.28 (2025-02-14) | 34.17 (2025-04-08) | 48% | third | 2025-04-24, 48.15 | 7.5% | 2025-05-27, 66.02 | peak | +37.1% |  | 1x |
| 2025-02-19 | TEAM | 322.94 (2025-02-10) | 183.84 (2025-04-08) | 43% | db | 2025-04-24, 225.08 | 14.3% | 2025-06-20, 189.53 | stop | -15.8% |  | 1x |
| 2025-02-19 | WDAY | 307.21 (2024-02-26) | 210.47 (2025-04-08) | 31% | db | 2025-04-24, 236.87 | 9.6% | 2025-08-11, 213.69 | stop | -9.8% |  | 1x |
| 2025-02-19 | SNOW | 234.03 (2024-02-27) | 130.53 (2025-04-04) | 44% | db | 2025-04-24, 158.66 | 13.7% | 2025-08-28, 241.00 | peak | +51.9% |  | 1x |
| 2025-02-19 | NOW | 234.08 (2025-01-28) | 144.33 (2025-04-04) | 38% | db | 2025-04-24, 187.71 | 19.5% | 2026-01-02, 147.45 | stop | -21.4% |  | 1x |
| 2025-02-19 | SHOP.TO | 129.33 (2025-02-18) | 77.15 (2025-04-08) | 40% | third | 2025-04-25, 97.18 | 2.7% | 2025-05-06, 93.50 | stop | -3.8% |  | 1x |
| 2025-02-19 | RKLB | 31.57 (2025-01-23) | 16.37 (2025-04-04) | 48% | third | 2025-04-25, 22.38 | 4.2% | 2025-05-09, 20.51 | stop | -8.4% |  | 1x |
| 2025-02-19 | ALNY | 300.55 (2024-10-16) | 224.32 (2025-04-08) | 25% | db | 2025-04-25, 251.56 | 10.0% | 2025-05-30, 304.56 | peak | +21.1% |  | 1x |
| 2025-02-19 | NVDA | 148.80 (2025-01-06) | 93.92 (2025-04-04) | 37% | db | 2025-04-25, 110.55 | 12.7% | 2025-06-25, 153.69 | peak | +39.0% | yes | 2x |
| 2025-02-19 | PME.AX | 187.49 (2025-02-19) | 105.29 (2025-04-07) | 44% | third | 2025-04-25, 133.38 | 0.5% | 2025-07-03, 201.16 | peak | +50.8% | yes | 2x |
| 2025-02-19 | SOFI | 18.03 (2025-01-23) | 9.50 (2025-04-08) | 47% | third | 2025-04-28, 13.20 | 6.5% | 2025-06-30, 18.21 | peak | +38.0% |  | 1x |
| 2025-02-19 | FIX | 547.07 (2025-01-22) | 295.15 (2025-04-04) | 46% | third | 2025-04-28, 392.59 | 3.4% | 2025-07-17, 548.51 | peak | +39.7% |  | 1x |
| 2025-02-19 | RDDT | 225.23 (2025-02-07) | 86.91 (2025-04-04) | 61% | db | 2025-04-29, 122.14 | 27.2% | 2025-08-13, 234.77 | peak | +92.2% |  | 1x |
| 2025-02-19 | FUTU | 123.97 (2024-10-07) | 73.63 (2025-04-10) | 41% | third | 2025-04-30, 90.85 | 0.5% | 2025-07-08, 128.47 | peak | +41.4% |  | 1x |
| 2025-02-19 | CRDO | 85.50 (2025-01-22) | 33.30 (2025-04-04) | 61% | db | 2025-05-02, 48.26 | 27.8% | 2025-06-18, 85.59 | peak | +77.4% |  | 1x |
| 2025-02-19 | ANET | 129.82 (2025-01-22) | 64.37 (2025-04-04) | 50% | third | 2025-05-02, 91.02 | 5.3% | 2025-08-06, 138.78 | peak | +52.5% | yes | 2x |
| 2025-02-19 | NET | 176.50 (2025-02-13) | 97.08 (2025-04-04) | 45% | third | 2025-05-05, 124.64 | 0.9% | 2025-05-06, 122.29 | stop | -1.9% |  | 1x |
| 2025-02-19 | SN | 114.44 (2025-02-13) | 65.64 (2025-04-08) | 43% | third | 2025-05-05, 82.53 | 0.8% | 2025-05-06, 80.08 | stop | -3.0% |  | 1x |
| 2025-02-19 | AFRM | 80.98 (2025-02-18) | 35.75 (2025-04-04) | 56% | third | 2025-05-05, 52.09 | 2.4% | 2025-05-09, 46.41 | stop | -10.9% | yes | 2x |
| 2025-02-19 | BS6.SI | 2.15 (2025-02-19) | 1.25 (2025-04-09) | 42% | third | 2025-05-08, 1.57 | 1.2% | 2025-05-23, 1.52 | stop | -3.1% | yes | 2x |
| 2025-02-19 | DDOG | 168.65 (2024-12-06) | 87.00 (2025-04-08) | 48% | db | 2025-05-08, 109.22 | 18.6% | 2025-11-06, 190.82 | peak | +74.7% | yes | 2x |
| 2025-02-19 | IOT | 60.96 (2025-02-18) | 33.46 (2025-04-04) | 45% | third | 2025-05-09, 43.30 | 1.6% | 2025-06-10, 41.94 | stop | -3.1% |  | 1x |
| 2025-02-19 | ALAB | 145.81 (2024-12-26) | 52.94 (2025-04-04) | 64% | db | 2025-05-12, 80.28 | 32.2% | 2025-08-06, 174.39 | peak | +117.2% |  | 1x |
| 2025-02-19 | PDD | 157.57 (2024-05-24) | 88.35 (2025-04-10) | 44% | third | 2025-05-13, 119.45 | 6.7% | 2025-05-27, 102.98 | stop | -13.8% |  | 1x |
| 2025-02-19 | WTC.AX | 94.29 (2024-10-01) | 45.49 (2025-04-07) | 52% | third | 2025-05-13, 64.85 | 4.8% | 2025-09-03, 61.37 | stop | -5.4% |  | 1x |
| 2025-02-19 | LOTB.BR | 13433.67 (2024-10-17) | 8336.51 (2025-04-07) | 38% | third | 2025-05-28, 10219.22 | 1.8% | 2025-05-29, 9992.33 | stop | -2.2% |  | 1x |
| 2025-02-19 | UTHR | 410.00 (2024-11-08) | 278.89 (2025-04-10) | 32% | third | 2025-06-03, 324.20 | 0.5% | 2025-06-05, 319.71 | stop | -1.4% |  | 1x |
| 2025-02-19 | MDB | 451.52 (2024-02-23) | 145.85 (2025-04-08) | 68% | db | 2025-06-05, 225.38 | 32.7% | 2026-06-08, 352.56 | time | +56.4% |  | 1x |
| 2025-02-19 | LLY | 945.62 (2024-08-30) | 706.82 (2025-05-23) | 25% | third | 2025-06-11, 800.81 | 1.8% | 2025-06-17, 783.61 | stop | -2.1% | yes | 2x |

## 5. Named compounders: when did the system first flag them?

| Ticker | Obvious from | First month-end in score top quintile | First score top quintile ∩ buy state | Price gain from that flag to the later high |
|---|---:|---|---|---:|
| NVDA | 2016 | 2014-11-28 | 2014-11-28 | +47558% |
| AMD | 2018 | 2018-02-28 | 2018-07-31 | +3443% |
| AVGO | 2016 | 2011-12-30 | 2012-02-29 | +17842% |
| ANET | 2017 | 2015-03-31 | 2015-08-31 | +4921% |
| NFLX | 2015 | 2011-12-30 | 2014-01-31 | +2190% |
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
| FICO | 2021 | 2016-07-29 | 2016-07-29 | +1782% |
| APP | 2024 | 2023-11-30 | 2024-02-29 | +1128% |
| VRT | 2023 | 2023-10-31 | 2023-10-31 | +861% |
| FIX | 2023 | 2015-10-30 | 2015-10-30 | +6833% |
| PWR | 2022 | 2012-05-31 | 2012-05-31 | +3446% |
| CLS.TO | 2024 | 2025-07-31 | 2025-07-31 | +135% |
| SHOP.TO | 2017 | 2016-03-31 | 2017-01-31 | +3461% |
| MELI | 2017 | 2011-12-30 | 2012-03-30 | +2643% |
| LLY | 2023 | 2020-05-29 | 2020-05-29 | +911% |
| ASML | 2017 | not in universe/prices | | |
| 2330.TW | 2020 | not in universe/prices | | |
| RHM.DE | 2023 | 2012-05-31 | 2025-05-30 | +9% |
| SAP | 2024 | not in universe/prices | | |
| HOOD | 2025 | 2024-08-30 | 2025-02-28 | +204% |
| CVNA | 2024 | 2021-08-31 | 2021-08-31 | +46% |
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

- FMP symbols requested: 1070; with income statements: 1069; with ≥ 40 quarters (10y): 954; median first quarter: 2000-03-31; median earnings rows: 78
- Tickers with usable quarters: 1069; median quarters per ticker: 83; earliest usable quarter overall: 1985-01-31

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
