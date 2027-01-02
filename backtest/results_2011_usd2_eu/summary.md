# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-02 07:27 UTC · 181 month-ends 2011-12-30 → 2026-12-31 · 944 tickers with prices · 966 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 10305 | +0.4% | +1.3% | +2.9% | +6.6% | 50% | +19.9% | +1.0% |
| 2 | 10516 | +0.2% | +0.5% | +1.2% | +3.1% | 50% | +16.3% | -2.5% |
| 3 | 10615 | +0.2% | +0.5% | +0.8% | +1.9% | 49% | +15.3% | -3.7% |
| 4 | 10677 | +0.3% | +0.9% | +2.0% | +4.1% | 52% | +17.4% | -1.5% |
| 5 | 10676 | +0.3% | +0.8% | +1.4% | +3.8% | 52% | +17.2% | -1.8% |
| 6 | 10582 | +0.5% | +1.4% | +2.9% | +6.0% | 53% | +19.3% | +0.3% |
| 7 | 10609 | +0.4% | +1.4% | +3.2% | +7.2% | 55% | +20.5% | +1.6% |
| 8 | 10536 | +0.6% | +1.8% | +3.4% | +6.6% | 53% | +20.0% | +1.0% |
| 9 | 10466 | +0.6% | +1.6% | +3.8% | +8.0% | 56% | +21.3% | +2.3% |
| 10 | 10265 | +0.8% | +2.3% | +4.5% | +9.0% | 55% | +22.4% | +3.4% |

Top decile minus bottom decile, 12M excess return: **+2.4 pp**; rank correlation of decile vs 12M excess: **0.78**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 97484 | 13.2% | 2.9% | 4.5% |
| Score decile 10 | 9495 | 18.3% | 4.4% | 7.0% |
| Score decile 1 | 9542 | 14.7% | 4.1% | 5.0% |
| Score top quintile ∩ buy state | 6962 | 18.3% | 4.8% | 6.6% |
| Score top decile ∩ buy state | 3688 | 18.4% | 5.4% | 7.9% |
| Financials lane top decile ∩ buy state | 597 | 16.8% | 1.7% | 3.4% |
| Current gates proxy | 10172 | 18.1% | 5.3% | 7.9% |
| Inflection (buy state + accelerating growth) | 12581 | 16.5% | 4.3% | 5.4% |
| Score top quintile ∩ buy state OR Inflection | 15845 | 16.3% | 3.9% | 5.3% |
| Buy state, any score (all tickers) | 38900 | 13.4% | 3.0% | 4.3% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +11.2% / 59% (n=5084)
- 2020–22: +3.1% / 48% (n=2114)
- 2023–26: +9.4% / 50% (n=2297)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 47975 | +0.5% / +0.2% | 51% | +1.5% / +0.6% | 52% | +6.2% / +1.6% | 52% | +0.1% | +0.6% |
| Caution | 26034 | +0.3% / +0.2% | 51% | +0.8% / +0.2% | 51% | +3.6% / -0.0% | 50% | -0.0% | -1.0% |
| Ignition | 10 | +5.3% / +1.4% | 70% | +14.8% / +1.3% | 50% | +37.1% / +4.6% | 67% | +5.2% | +32.2% |
| Pullback-buy | 200 | +0.5% / -0.6% | 47% | +1.3% / -0.2% | 50% | +5.9% / +1.3% | 53% | +0.5% | +1.2% |
| Breakout | 5095 | +0.4% / +0.1% | 51% | +0.9% / -0.4% | 49% | +6.7% / +1.4% | 53% | +0.1% | +2.6% |
| Confirmed trend | 36695 | +0.4% / +0.1% | 51% | +1.0% / +0.0% | 50% | +5.7% / +1.0% | 52% | +0.1% | +1.7% |
| Base | 40952 | +0.1% / +0.0% | 50% | +0.5% / +0.0% | 50% | +2.3% / -0.1% | 50% | -0.2% | -1.9% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 5472 | +0.8% | +2.4% | +9.7% | 57% |
| Caution | 3305 | +0.5% | +1.9% | +7.7% | 54% |
| Pullback-buy | 47 | +4.1% | +3.7% | +9.3% | 63% |
| Breakout | 925 | +0.6% | +1.0% | +9.9% | 54% |
| Confirmed trend | 6413 | +0.7% | +2.2% | +9.5% | 54% |
| Base | 4591 | +0.6% | +1.2% | +5.9% | 54% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2011-12-30 → 2026-11-30 (180 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +17.6% | +26.1% | 0.74 | -38.8% | 54% | 4 |
| Financials lane: top quintile ∩ Buy state | +16.4% | +17.4% | 0.96 | -27.3% | 63% | 7 |
| Score top decile | +22.3% | +18.1% | 1.21 | -37.5% | 70% | 57 |
| Score top quintile ∩ Buy state | +22.8% | +18.2% | 1.23 | -33.3% | 63% | 41 |
| Score top decile ∩ Buy state | +24.6% | +19.2% | 1.25 | -27.3% | 67% | 21 |
| Score top decile ∩ Confirmed trend | +25.8% | +19.7% | 1.28 | -29.1% | 68% | 19 |
| Buy state only (all tickers) | +17.9% | +14.1% | 1.24 | -20.0% | 70% | 232 |
| Inflection (buy state + accelerating growth) | +21.2% | +16.5% | 1.25 | -32.1% | 64% | 75 |
| Score top quintile ∩ Buy state OR Inflection | +20.8% | +16.0% | 1.27 | -31.2% | 66% | 94 |
| Current gates proxy (beat≥2Q, rev≥20%) | +27.1% | +18.1% | 1.42 | -24.8% | 68% | 63 |
| 12-1 momentum top decile (all) | +25.8% | +18.4% | 1.35 | -22.4% | 71% | 87 |
| Scored universe (equal weight) | +18.1% | +15.2% | 1.18 | -27.7% | 68% | 581 |
| All tickers (equal weight) | +16.9% | +14.9% | 1.13 | -24.5% | 69% | 867 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +23.6% | +18.8% | 1.23 | -28.0% | 63% | 21 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +24.2% | +19.2% | 1.24 | -30.8% | 63% | 19 |
| Score top decile + NDX storm-warning regime | +21.9% | +16.5% | 1.30 | -20.6% | 67% | 57 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +21.2% | +15.6% | 1.32 | -18.8% | 61% | 75 |
| Scored universe (equal weight) + NDX storm-warning regime | +17.7% | +13.6% | 1.28 | -18.8% | 64% | 581 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +23.9% | +18.9% | 1.24 | -26.1% | 63% | 21 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +24.5% | +19.3% | 1.24 | -29.1% | 63% | 19 |
| Score top decile + NDX storm-warning, all-or-nothing | +22.2% | +16.6% | 1.30 | -20.5% | 67% | 57 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +21.2% | +15.8% | 1.31 | -20.5% | 62% | 75 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +17.7% | +13.9% | 1.25 | -23.9% | 65% | 581 |
| S&P 500 | +12.4% | +13.9% | 0.91 | -24.8% | 66% |  |
| S&P 500 + NDX storm-warning regime | +12.3% | +12.5% | 0.99 | -19.1% | 63% |  |
| MSCI ACWI (ETF) | +10.9% | +13.6% | 0.83 | -25.7% | 66% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **1233** across 658 tickers (981 episodes in names with fundamentals). Median gain 179%, median length 622 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 1233 | 94% | **79%** | 45% | 48% |
| Technical buy state (any) | with fundamentals | 981 | 95% | **79%** | 46% | 48% |
| Score top quintile | with fundamentals | 981 | 52% | **42%** | 33% |  |
| Score top quintile ∩ buy state | with fundamentals | 981 | 46% | **32%** | 18% | 34% |
| Current gates proxy | with fundamentals | 981 | 41% | **27%** | 19% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 981 | 80% | **58%** | 31% | 39% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 981 | 83% | **62%** | 33% | 41% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=1194): median drawdown from peak when the state first turned Caution/Exit **-18%**; median worst drawdown in the 12 months after the peak -38%; episodes with no Caution/Exit within the sample: 3%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2011 | 1 | 0% | 100% | 100% | 100% |
| 2012 | 81 | 33% | 58% | 63% | 91% |
| 2013 | 29 | 48% | 55% | 59% | 90% |
| 2014 | 12 | 42% | 58% | 67% | 92% |
| 2015 | 15 | 67% | 87% | 93% | 100% |
| 2016 | 72 | 36% | 68% | 72% | 86% |
| 2017 | 25 | 52% | 76% | 80% | 92% |
| 2018 | 27 | 70% | 93% | 96% | 100% |
| 2019 | 44 | 64% | 75% | 84% | 89% |
| 2020 | 336 | 16% | 47% | 50% | 71% |
| 2021 | 8 | 0% | 25% | 25% | 38% |
| 2022 | 109 | 50% | 64% | 70% | 78% |
| 2023 | 65 | 35% | 71% | 74% | 86% |
| 2024 | 61 | 41% | 69% | 77% | 87% |
| 2025 | 82 | 20% | 51% | 55% | 80% |
| 2026 | 14 | 0% | 0% | 0% | 7% |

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
| VRT | 2022-06-13 | 2026-05-14 | +3915% | 2023-12-29 | 18% | 2023-04-28 | 62% | yes | -36% |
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
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +23.3% | -38.3% | 2026-11-20 | 1.13 | 1511 | 38% | +7.2% | -2.5% | 6% | 0% | 60 / 98 | 27.1 | 46 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +22.7% | -35.6% | 2026-11-20 | 1.14 | 1511 | 38% | +7.2% | -2.5% | 6% | 0% | 60 / 98 | 27.1 | 46 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.3% | -30.6% | 2018-12-24 | 1.16 | 1344 | 40% | +7.7% | -2.2% | 6% | 0% | 75 / 106 | 25.9 | 46 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.1% | -30.4% | 2026-11-20 | 1.21 | 921 | 44% | +11.5% | -2.2% | 10% | 1% | 108 / 147 | 24.7 | 46 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +24.7% | -28.0% | 2023-03-13 | 1.23 | 921 | 44% | +11.5% | -2.2% | 10% | 1% | 108 / 147 | 24.7 | 46 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -28.1% | 2023-03-13 | 1.19 | 841 | 43% | +9.6% | -2.8% | 9% | 0% | 108 / 146 | 22.5 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +26.0% | -27.6% | 2018-12-24 | 1.23 | 765 | 48% | +14.2% | -0.6% | 11% | 2% | 132 / 176 | 24.7 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +25.6% | -26.7% | 2018-12-24 | 1.27 | 765 | 48% | +14.2% | -0.6% | 11% | 2% | 132 / 176 | 24.7 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +25.6% | -27.2% | 2023-02-24 | 1.27 | 765 | 50% | +14.1% | -0.1% | 11% | 1% | 132 / 176 | 24.7 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.9% | -27.2% | 2018-12-24 | 1.20 | 730 | 47% | +11.5% | -1.2% | 10% | 1% | 126 / 167 | 22.4 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +25.1% | -27.4% | 2018-12-24 | 1.30 | 913 | 48% | +13.5% | -1.1% | 11% | 1% | 132 / 178 | 29.8 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +25.1% | -27.7% | 2018-12-24 | 1.31 | 945 | 48% | +13.8% | -0.8% | 11% | 1% | 134 / 180 | 31.2 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +23.6% | -24.6% | 2023-03-13 | 1.25 | 742 | 50% | +26.3% | +0.3% | 15% | 4% | 190 / 321 | 43.6 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +24.5% | -26.7% | 2023-03-13 | 1.25 | 704 | 49% | +22.4% | -0.2% | 14% | 3% | 170 / 281 | 36.2 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +26.2% | -28.0% | 2018-12-24 | 1.26 | 758 | 49% | +15.9% | -0.5% | 12% | 2% | 148 / 200 | 27.8 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +25.7% | -29.2% | 2018-12-24 | 1.27 | 763 | 49% | +15.9% | -0.6% | 12% | 2% | 146 / 196 | 27.3 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +26.4% | -27.5% | 2018-12-24 | 1.29 | 780 | 49% | +16.6% | -0.3% | 12% | 2% | 142 / 193 | 27.6 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.8% | -27.4% | 2018-12-24 | 1.25 | 765 | 48% | +14.2% | -0.6% | 11% | 2% | 132 / 176 | 24.7 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.7% | -30.7% | 2019-03-06 | 1.15 | 765 | 48% | +14.2% | -0.6% | 11% | 2% | 132 / 176 | 24.7 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +24.0% | -30.4% | 2022-06-13 | 1.26 | 765 | 48% | +14.2% | -0.6% | 11% | 2% | 132 / 176 | 24.7 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +27.8% | -36.1% | 2022-06-13 | 1.22 | 765 | 48% | +14.2% | -0.6% | 11% | 2% | 132 / 176 | 24.7 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +21.4% | -26.8% | 2018-12-24 | 1.17 | 789 | 50% | +9.4% | -0.1% | 9% | 1% | 107 / 152 | 21.9 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +24.3% | -26.7% | 2018-12-24 | 1.25 | 777 | 48% | +12.7% | -0.6% | 11% | 2% | 123 / 169 | 24.0 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +25.5% | -28.4% | 2023-02-24 | 1.26 | 643 | 45% | +13.5% | -2.2% | 10% | 1% | 119 / 167 | 19.7 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +24.6% | -26.7% | 2018-12-24 | 1.26 | 743 | 48% | +13.9% | -0.6% | 10% | 1% | 132 / 177 | 24.1 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +25.2% | -27.5% | 2023-02-24 | 1.27 | 692 | 48% | +14.1% | -0.9% | 11% | 1% | 132 / 176 | 22.3 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +24.8% | -29.5% | 2018-12-24 | 1.27 | 624 | 47% | +14.2% | -0.9% | 11% | 1% | 132 / 177 | 20.3 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +22.9% | -28.7% | 2023-02-24 | 1.17 | 556 | 48% | +13.7% | -0.8% | 10% | 1% | 130 / 174 | 17.7 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +29.3% | -26.7% | 2018-12-24 | 1.41 | 957 | 49% | +16.3% | -0.4% | 12% | 1% | 126 / 168 | 29.5 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +29.4% | -27.3% | 2025-04-07 | 1.42 | 957 | 50% | +15.9% | -0.1% | 12% | 1% | 126 / 168 | 29.5 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +20.4% | -22.6% | 2023-02-24 | 1.16 | 765 | 48% | +14.2% | -0.6% | 11% | 2% | 132 / 176 | 24.7 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +22.3% | -24.0% | 2023-02-10 | 1.22 | 765 | 48% | +14.2% | -0.6% | 11% | 2% | 132 / 176 | 24.7 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +20.6% | -28.1% | 2022-08-26 | 1.16 | 765 | 48% | +14.2% | -0.6% | 11% | 2% | 132 / 176 | 24.7 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +22.0% | -21.7% | 2019-01-16 | 1.20 | 765 | 48% | +14.2% | -0.6% | 11% | 2% | 132 / 176 | 24.7 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +31.5% | -30.6% | 2023-10-27 | 1.32 | 765 | 48% | +14.2% | -0.6% | 11% | 2% | 132 / 176 | 24.7 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +27.3% | -28.4% | 2023-02-24 | 1.27 | 765 | 48% | +14.2% | -0.6% | 11% | 2% | 132 / 176 | 24.7 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +26.9% | -27.7% | 2023-02-24 | 1.27 | 765 | 48% | +14.2% | -0.6% | 11% | 2% | 132 / 176 | 24.7 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +25.0% | -26.7% | 2018-12-24 | 1.26 | 872 | 48% | +14.3% | -1.0% | 11% | 1% | 122 / 166 | 26.1 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +26.0% | -27.8% | 2020-04-03 | 1.29 | 872 | 48% | +14.3% | -1.0% | 11% | 1% | 122 / 166 | 26.1 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +29.8% | -31.0% | 2020-04-03 | 1.36 | 872 | 48% | +14.3% | -1.0% | 11% | 1% | 122 / 166 | 26.1 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +27.0% | -28.8% | 2020-04-03 | 1.31 | 872 | 48% | +14.3% | -1.0% | 11% | 1% | 122 / 166 | 26.1 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +30.7% | -32.1% | 2020-04-03 | 1.38 | 872 | 48% | +14.3% | -1.0% | 11% | 1% | 122 / 166 | 26.1 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +31.1% | -32.0% | 2020-04-03 | 1.39 | 872 | 48% | +14.3% | -1.0% | 11% | 1% | 122 / 166 | 26.1 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +26.3% | -28.3% | 2020-04-03 | 1.29 | 895 | 49% | +14.0% | -0.6% | 10% | 1% | 112 / 157 | 25.5 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +29.6% | -31.7% | 2020-04-03 | 1.36 | 895 | 49% | +14.0% | -0.6% | 10% | 1% | 112 / 157 | 25.5 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +30.3% | -32.8% | 2020-04-03 | 1.37 | 895 | 49% | +14.0% | -0.6% | 10% | 1% | 112 / 157 | 25.5 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +30.8% | -32.7% | 2020-04-03 | 1.38 | 895 | 49% | +14.0% | -0.6% | 10% | 1% | 112 / 157 | 25.5 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +25.5% | -29.1% | 2023-03-13 | 1.24 | 788 | 47% | +13.8% | -1.1% | 11% | 2% | 133 / 178 | 25.1 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +31.5% | -29.1% | 2023-03-13 | 1.37 | 788 | 47% | +13.8% | -1.1% | 11% | 2% | 133 / 178 | 25.1 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +31.5% | -26.7% | 2018-12-24 | 1.40 | 765 | 48% | +14.2% | -0.6% | 11% | 2% | 132 / 176 | 24.7 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +25.5% | -30.6% | 2023-10-27 | 1.19 | 765 | 48% | +14.2% | -0.6% | 11% | 2% | 132 / 176 | 24.7 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +27.1% | -32.0% | 2023-10-27 | 1.24 | 765 | 48% | +14.2% | -0.6% | 11% | 2% | 132 / 176 | 24.7 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +25.3% | -29.2% | 2023-02-24 | 1.25 | 765 | 48% | +14.2% | -0.6% | 11% | 2% | 132 / 176 | 24.7 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +25.5% | -30.6% | 2023-10-27 | 1.19 | 765 | 48% | +14.2% | -0.6% | 11% | 2% | 132 / 176 | 24.7 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +26.9% | -30.6% | 2023-10-27 | 1.23 | 765 | 48% | +14.2% | -0.6% | 11% | 2% | 132 / 176 | 24.7 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +25.6% | -30.3% | 2023-10-27 | 1.21 | 765 | 48% | +14.2% | -0.6% | 11% | 2% | 132 / 176 | 24.7 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +31.5% | -30.3% | 2023-10-27 | 1.34 | 765 | 48% | +14.2% | -0.6% | 11% | 2% | 132 / 176 | 24.7 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +33.2% | -31.7% | 2023-10-27 | 1.39 | 765 | 48% | +14.2% | -0.6% | 11% | 2% | 132 / 176 | 24.7 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +31.5% | -26.7% | 2018-12-24 | 1.39 | 765 | 48% | +14.2% | -0.6% | 11% | 2% | 132 / 176 | 24.7 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +31.5% | -30.3% | 2023-10-27 | 1.34 | 765 | 48% | +14.2% | -0.6% | 11% | 2% | 132 / 176 | 24.7 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +33.0% | -30.3% | 2023-10-27 | 1.38 | 765 | 48% | +14.2% | -0.6% | 11% | 2% | 132 / 176 | 24.7 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +28.7% | -30.3% | 2023-10-27 | 1.30 | 765 | 48% | +14.2% | -0.6% | 11% | 2% | 132 / 176 | 24.7 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +30.3% | -30.3% | 2023-10-27 | 1.33 | 765 | 48% | +14.2% | -0.6% | 11% | 2% | 132 / 176 | 24.7 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +31.4% | -30.3% | 2023-10-27 | 1.36 | 765 | 48% | +14.2% | -0.6% | 11% | 2% | 132 / 176 | 24.7 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +32.3% | -30.3% | 2023-10-27 | 1.37 | 765 | 48% | +14.2% | -0.6% | 11% | 2% | 132 / 176 | 24.7 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm, 2x in V windows | +35.5% | -26.7% | 2018-12-24 | 1.53 | 957 | 49% | +16.3% | -0.4% | 12% | 1% | 126 / 168 | 29.5 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +37.0% | -30.1% | 2023-10-27 | 1.52 | 957 | 49% | +16.3% | -0.4% | 12% | 1% | 126 / 168 | 29.5 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed [executed one close later] | +36.1% | -30.8% | 2023-10-27 | 1.49 | 957 | 50% | +15.9% | -0.1% | 12% | 1% | 126 / 168 | 29.5 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm, 2x in V windows | +35.8% | -26.7% | 2018-12-24 | 1.53 | 954 | 49% | +18.0% | -0.4% | 13% | 1% | 128 / 173 | 30.2 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +37.3% | -30.2% | 2023-10-27 | 1.51 | 954 | 49% | +18.0% | -0.4% | 13% | 1% | 128 / 173 | 30.2 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm, 2x in V windows | +35.8% | -28.1% | 2018-12-24 | 1.52 | 927 | 49% | +18.2% | -0.3% | 13% | 1% | 135 / 181 | 30.8 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +37.2% | -30.2% | 2023-10-27 | 1.50 | 927 | 49% | +18.2% | -0.3% | 13% | 1% | 135 / 181 | 30.8 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm, 2x in V windows | +34.7% | -29.5% | 2026-11-20 | 1.48 | 960 | 48% | +17.8% | -0.8% | 13% | 1% | 132 / 179 | 31.4 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +36.1% | -30.2% | 2023-10-27 | 1.46 | 960 | 48% | +17.8% | -0.8% | 13% | 1% | 132 / 179 | 31.4 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +32.6% | -30.1% | 2023-10-27 | 1.44 | 957 | 49% | +16.3% | -0.4% | 12% | 1% | 126 / 168 | 29.5 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book [executed one close later] | +32.3% | -30.8% | 2023-10-27 | 1.43 | 957 | 50% | +15.9% | -0.1% | 12% | 1% | 126 / 168 | 29.5 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +34.2% | -30.1% | 2023-10-27 | 1.47 | 957 | 49% | +16.3% | -0.4% | 12% | 1% | 126 / 168 | 29.5 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book [executed one close later] | +33.8% | -30.8% | 2023-10-27 | 1.46 | 957 | 50% | +15.9% | -0.1% | 12% | 1% | 126 / 168 | 29.5 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +35.4% | -30.1% | 2023-10-27 | 1.49 | 957 | 49% | +16.3% | -0.4% | 12% | 1% | 126 / 168 | 29.5 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book [executed one close later] | +35.0% | -30.8% | 2023-10-27 | 1.48 | 957 | 50% | +15.9% | -0.1% | 12% | 1% | 126 / 168 | 29.5 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +36.2% | -30.1% | 2023-10-27 | 1.51 | 957 | 49% | +16.3% | -0.4% | 12% | 1% | 126 / 168 | 29.5 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +35.8% | -30.8% | 2023-10-27 | 1.49 | 957 | 50% | +15.9% | -0.1% | 12% | 1% | 126 / 168 | 29.5 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +25.1% | -31.8% | 2026-11-20 | 1.19 | 877 | 49% | +14.2% | -0.5% | 11% | 2% | 134 / 178 | 28.5 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +24.3% | -29.3% | 2018-12-24 | 1.22 | 877 | 49% | +14.2% | -0.5% | 11% | 2% | 134 / 178 | 28.5 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +23.4% | -28.5% | 2023-03-15 | 1.19 | 886 | 48% | +12.2% | -0.8% | 10% | 1% | 126 / 166 | 26.8 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +26.1% | -36.5% | 2022-06-13 | 1.17 | 877 | 49% | +14.2% | -0.5% | 11% | 2% | 134 / 178 | 28.5 | 46 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +31.0% | -29.3% | 2018-12-24 | 1.33 | 877 | 49% | +14.2% | -0.5% | 11% | 2% | 134 / 178 | 28.5 | 46 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.8% | -36.5% | 2026-11-20 | 1.12 | 695 | 45% | +11.7% | -2.3% | 9% | 1% | 119 / 160 | 20.3 | 46 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.3% | -32.0% | 2026-11-20 | 1.13 | 695 | 45% | +11.7% | -2.3% | 9% | 1% | 119 / 160 | 20.3 | 46 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.7% | -30.9% | 2019-01-14 | 1.14 | 657 | 47% | +10.8% | -1.5% | 9% | 1% | 118 / 158 | 18.9 | 46 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +26.3% | -28.8% | 2026-11-20 | 1.21 | 769 | 50% | +16.8% | +0.0% | 12% | 1% | 153 / 198 | 27.8 | 46 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +25.2% | -27.3% | 2023-03-13 | 1.22 | 769 | 50% | +16.8% | +0.0% | 12% | 1% | 153 / 198 | 27.8 | 46 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +25.1% | -30.2% | 2023-03-13 | 1.20 | 783 | 49% | +15.3% | -0.3% | 11% | 1% | 149 / 184 | 26.3 | 46 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +22.1% | -27.5% | 2018-12-24 | 1.19 | 769 | 50% | +16.8% | +0.0% | 12% | 1% | 153 / 198 | 27.8 | 46 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.8% | -29.5% | 2019-03-06 | 1.07 | 769 | 50% | +16.8% | +0.0% | 12% | 1% | 153 / 198 | 27.8 | 46 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +23.2% | -29.7% | 2022-06-13 | 1.19 | 769 | 50% | +16.8% | +0.0% | 12% | 1% | 153 / 198 | 27.8 | 46 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +27.1% | -34.9% | 2022-06-13 | 1.18 | 769 | 50% | +16.8% | +0.0% | 12% | 1% | 153 / 198 | 27.8 | 46 |
| Db10.U75.Dn30 | daily | Caution/Exit | drift | storm | +26.9% | -35.0% | 2026-11-25 | 1.15 | 919 | 36% | +7.4% | -3.0% | 7% | 0% | 58 / 94 | 15.7 | 26 |
| Db10.U75.Dn30 | daily | Caution/Exit | monthly EW | storm | +26.2% | -32.4% | 2026-11-25 | 1.16 | 919 | 36% | +7.4% | -3.0% | 7% | 0% | 58 / 94 | 15.7 | 26 |
| Db10.U75.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.2% | -29.3% | 2026-11-25 | 1.13 | 810 | 38% | +7.6% | -2.5% | 7% | 0% | 75 / 101 | 14.9 | 26 |
| Db10.U75.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.1% | -26.9% | 2023-02-10 | 1.22 | 532 | 43% | +12.4% | -2.9% | 12% | 0% | 100 / 141 | 13.7 | 26 |
| Db10.U75.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +29.0% | -26.2% | 2023-02-10 | 1.25 | 532 | 43% | +12.4% | -2.9% | 12% | 0% | 100 / 141 | 13.7 | 26 |
| Db10.U75.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.1% | -25.2% | 2025-04-07 | 1.13 | 477 | 42% | +9.5% | -4.0% | 10% | 0% | 99 / 139 | 12.1 | 26 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +30.3% | -25.9% | 2025-04-07 | 1.24 | 445 | 50% | +16.6% | -0.2% | 13% | 1% | 126 / 171 | 13.9 | 26 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +29.8% | -24.9% | 2023-02-10 | 1.28 | 445 | 50% | +16.6% | -0.2% | 13% | 1% | 126 / 171 | 13.9 | 26 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +29.4% | -25.9% | 2025-04-07 | 1.27 | 445 | 50% | +16.4% | +0.1% | 12% | 1% | 126 / 171 | 13.9 | 26 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.9% | -25.7% | 2018-12-24 | 1.15 | 419 | 46% | +11.4% | -2.1% | 11% | 0% | 118 / 157 | 12.1 | 26 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +26.3% | -26.4% | 2018-12-24 | 1.25 | 445 | 50% | +16.6% | -0.2% | 13% | 1% | 126 / 171 | 13.9 | 26 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +22.6% | -32.3% | 2019-03-06 | 1.13 | 445 | 50% | +16.6% | -0.2% | 13% | 1% | 126 / 171 | 13.9 | 26 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +28.0% | -28.6% | 2022-02-22 | 1.27 | 445 | 50% | +16.6% | -0.2% | 13% | 1% | 126 / 171 | 13.9 | 26 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +32.9% | -35.7% | 2020-03-19 | 1.27 | 445 | 50% | +16.6% | -0.2% | 13% | 1% | 126 / 171 | 13.9 | 26 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +34.4% | -24.7% | 2025-04-07 | 1.45 | 630 | 51% | +19.7% | +0.5% | 14% | 1% | 118 / 163 | 18.8 | 26 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +34.2% | -26.6% | 2025-04-07 | 1.44 | 630 | 51% | +19.1% | +0.5% | 14% | 1% | 118 / 163 | 18.8 | 26 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +41.9% | -32.4% | 2023-10-27 | 1.52 | 630 | 51% | +19.7% | +0.5% | 14% | 1% | 118 / 163 | 18.8 | 26 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +40.9% | -33.8% | 2023-10-27 | 1.50 | 630 | 51% | +19.1% | +0.5% | 14% | 1% | 118 / 163 | 18.8 | 26 |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +29.9% | -27.6% | 2018-12-24 | 1.25 | 523 | 50% | +17.0% | +0.1% | 13% | 2% | 137 / 177 | 16.9 | 26 |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.7% | -27.3% | 2018-12-24 | 1.27 | 523 | 50% | +17.0% | +0.1% | 13% | 2% | 137 / 177 | 16.9 | 26 |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.8% | -27.4% | 2018-12-24 | 1.18 | 533 | 48% | +12.8% | -0.8% | 12% | 1% | 125 / 161 | 15.6 | 26 |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.3% | -29.1% | 2026-11-23 | 1.10 | 416 | 47% | +12.3% | -2.1% | 10% | 1% | 118 / 156 | 11.9 | 26 |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.6% | -27.3% | 2020-03-12 | 1.12 | 416 | 47% | +12.3% | -2.1% | 10% | 1% | 118 / 156 | 11.9 | 26 |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.0% | -34.3% | 2016-05-13 | 1.06 | 393 | 48% | +10.5% | -1.5% | 10% | 1% | 118 / 151 | 11.0 | 26 |
| Db10.U75.Dn30 | month-end | Caution/Exit | drift | storm | +30.4% | -27.5% | 2018-12-24 | 1.25 | 459 | 51% | +20.1% | +0.5% | 14% | 1% | 153 / 200 | 16.7 | 26 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | storm | +29.1% | -26.6% | 2016-02-09 | 1.26 | 459 | 51% | +20.1% | +0.5% | 14% | 1% | 153 / 200 | 16.7 | 26 |
| Db10.U75.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.3% | -28.9% | 2018-12-24 | 1.18 | 469 | 49% | +16.7% | +0.0% | 14% | 1% | 151 / 180 | 15.5 | 26 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.6% | -28.0% | 2018-12-24 | 1.23 | 459 | 51% | +20.1% | +0.5% | 14% | 1% | 153 / 200 | 16.7 | 26 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.0% | -33.0% | 2019-03-06 | 1.11 | 459 | 51% | +20.1% | +0.5% | 14% | 1% | 153 / 200 | 16.7 | 26 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +27.0% | -29.1% | 2018-12-24 | 1.24 | 459 | 51% | +20.1% | +0.5% | 14% | 1% | 153 / 200 | 16.7 | 26 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | none | +31.4% | -33.2% | 2022-06-13 | 1.23 | 459 | 51% | +20.1% | +0.5% | 14% | 1% | 153 / 200 | 16.7 | 26 |
| Ab10.U75.An30 | daily | Caution/Exit | drift | storm | +26.7% | -36.8% | 2026-11-25 | 1.14 | 938 | 36% | +7.4% | -3.0% | 7% | 0% | 56 / 93 | 15.9 | 26 |
| Ab10.U75.An30 | daily | Caution/Exit | monthly EW | storm | +26.0% | -33.7% | 2026-11-25 | 1.15 | 938 | 36% | +7.4% | -3.0% | 7% | 0% | 56 / 93 | 15.9 | 26 |
| Ab10.U75.An30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.7% | -30.9% | 2026-11-25 | 1.11 | 824 | 37% | +7.6% | -2.5% | 7% | 0% | 74 / 100 | 15.0 | 26 |
| Ab10.U75.An30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.2% | -27.1% | 2023-02-22 | 1.21 | 540 | 44% | +13.1% | -2.6% | 12% | 0% | 100 / 143 | 14.1 | 26 |
| Ab10.U75.An30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +29.3% | -26.2% | 2023-02-22 | 1.26 | 540 | 44% | +13.1% | -2.6% | 12% | 0% | 100 / 143 | 14.1 | 26 |
| Ab10.U75.An30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.0% | -29.9% | 2020-04-09 | 1.12 | 482 | 41% | +10.3% | -3.9% | 11% | 0% | 99 / 140 | 12.3 | 26 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +31.3% | -26.1% | 2023-02-22 | 1.27 | 447 | 51% | +18.0% | +0.2% | 13% | 1% | 127 / 174 | 14.2 | 26 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +30.9% | -25.2% | 2023-02-22 | 1.31 | 447 | 51% | +18.0% | +0.2% | 13% | 1% | 127 / 174 | 14.2 | 26 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +30.3% | -26.6% | 2023-02-22 | 1.29 | 447 | 51% | +17.8% | +1.1% | 13% | 1% | 127 / 174 | 14.2 | 26 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.6% | -27.7% | 2018-12-24 | 1.16 | 418 | 46% | +12.7% | -2.0% | 11% | 0% | 118 / 160 | 12.2 | 26 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +27.1% | -27.7% | 2018-12-24 | 1.28 | 447 | 51% | +18.0% | +0.2% | 13% | 1% | 127 / 174 | 14.2 | 26 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +23.1% | -34.7% | 2019-10-08 | 1.16 | 447 | 51% | +18.0% | +0.2% | 13% | 1% | 127 / 174 | 14.2 | 26 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +28.8% | -28.9% | 2018-12-24 | 1.30 | 447 | 51% | +18.0% | +0.2% | 13% | 1% | 127 / 174 | 14.2 | 26 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +34.0% | -36.3% | 2020-03-19 | 1.30 | 447 | 51% | +18.0% | +0.2% | 13% | 1% | 127 / 174 | 14.2 | 26 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +35.7% | -24.5% | 2018-12-24 | 1.49 | 635 | 52% | +20.6% | +0.7% | 14% | 1% | 121 / 165 | 19.2 | 26 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +35.2% | -26.1% | 2025-04-07 | 1.47 | 635 | 52% | +20.1% | +1.5% | 14% | 1% | 121 / 165 | 19.2 | 26 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +43.3% | -28.6% | 2023-10-27 | 1.57 | 635 | 52% | +20.6% | +0.7% | 14% | 1% | 121 / 165 | 19.2 | 26 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +41.8% | -29.9% | 2023-10-27 | 1.53 | 635 | 52% | +20.1% | +1.5% | 14% | 1% | 121 / 165 | 19.2 | 26 |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +29.7% | -28.4% | 2018-12-24 | 1.25 | 531 | 50% | +17.0% | -0.3% | 13% | 2% | 137 / 177 | 17.1 | 26 |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +29.0% | -28.4% | 2018-12-24 | 1.28 | 531 | 50% | +17.0% | -0.3% | 13% | 2% | 137 / 177 | 17.1 | 26 |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.8% | -29.8% | 2018-12-24 | 1.17 | 541 | 47% | +13.0% | -1.7% | 11% | 1% | 122 / 160 | 15.8 | 26 |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.9% | -34.8% | 2026-12-14 | 1.11 | 416 | 47% | +13.3% | -2.1% | 10% | 1% | 118 / 157 | 12.0 | 26 |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +27.6% | -31.7% | 2026-12-14 | 1.13 | 416 | 47% | +13.3% | -2.1% | 10% | 1% | 118 / 157 | 12.0 | 26 |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.7% | -33.1% | 2019-01-14 | 1.06 | 393 | 49% | +11.3% | -0.7% | 10% | 1% | 118 / 153 | 11.0 | 26 |
| Ab10.U75.An30 | month-end | Caution/Exit | drift | storm | +29.6% | -30.2% | 2026-11-20 | 1.23 | 473 | 50% | +19.8% | +0.0% | 14% | 1% | 153 / 197 | 17.0 | 26 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | storm | +28.6% | -27.2% | 2026-11-20 | 1.25 | 473 | 50% | +19.8% | +0.0% | 14% | 1% | 153 / 197 | 17.0 | 26 |
| Ab10.U75.An30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +26.6% | -28.9% | 2018-12-24 | 1.16 | 481 | 49% | +16.4% | -0.5% | 13% | 1% | 149 / 179 | 15.7 | 26 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.1% | -28.0% | 2018-12-24 | 1.21 | 473 | 50% | +19.8% | +0.0% | 14% | 1% | 153 / 197 | 17.0 | 26 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.4% | -33.0% | 2019-03-06 | 1.09 | 473 | 50% | +19.8% | +0.0% | 14% | 1% | 153 / 197 | 17.0 | 26 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | trend half | +26.2% | -29.5% | 2022-06-13 | 1.21 | 473 | 50% | +19.8% | +0.0% | 14% | 1% | 153 / 197 | 17.0 | 26 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | none | +30.7% | -33.7% | 2022-06-13 | 1.21 | 473 | 50% | +19.8% | +0.0% | 14% | 1% | 153 / 197 | 17.0 | 26 |
| Db10x5.Q100x50.U75x50.Dn30 | daily | Caution/Exit | drift | storm | +28.4% | -40.3% | 2026-11-25 | 1.16 | 897 | 36% | +7.6% | -2.8% | 7% | 0% | 57 / 93 | 15.2 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +27.6% | -38.8% | 2026-11-25 | 1.16 | 897 | 36% | +7.6% | -2.8% | 7% | 0% | 57 / 93 | 15.2 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.8% | -35.2% | 2026-11-25 | 1.14 | 788 | 38% | +7.9% | -2.4% | 7% | 0% | 74 / 100 | 14.3 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.8% | -31.4% | 2026-11-20 | 1.16 | 522 | 43% | +12.1% | -2.7% | 12% | 0% | 99 / 139 | 13.3 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.9% | -29.8% | 2020-03-12 | 1.20 | 522 | 43% | +12.1% | -2.7% | 12% | 0% | 99 / 139 | 13.3 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.4% | -35.1% | 2020-04-09 | 1.05 | 462 | 42% | +9.9% | -3.6% | 11% | 0% | 99 / 138 | 11.7 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +31.2% | -29.2% | 2026-11-20 | 1.23 | 431 | 49% | +17.1% | -0.5% | 13% | 1% | 125 / 171 | 13.5 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +30.9% | -27.0% | 2025-04-07 | 1.27 | 431 | 49% | +17.1% | -0.5% | 13% | 1% | 125 / 171 | 13.5 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +30.5% | -28.7% | 2025-04-07 | 1.26 | 431 | 49% | +17.0% | -0.3% | 13% | 1% | 125 / 171 | 13.5 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.5% | -34.2% | 2020-04-09 | 1.09 | 400 | 46% | +11.9% | -1.9% | 12% | 0% | 117 / 158 | 11.6 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +27.4% | -25.8% | 2018-12-24 | 1.24 | 431 | 49% | +17.1% | -0.5% | 13% | 1% | 125 / 171 | 13.5 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +23.8% | -31.5% | 2019-10-08 | 1.13 | 431 | 49% | +17.1% | -0.5% | 13% | 1% | 125 / 171 | 13.5 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +28.5% | -30.0% | 2022-06-13 | 1.24 | 431 | 49% | +17.1% | -0.5% | 13% | 1% | 125 / 171 | 13.5 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +33.0% | -35.8% | 2022-06-13 | 1.24 | 431 | 49% | +17.1% | -0.5% | 13% | 1% | 125 / 171 | 13.5 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +35.6% | -27.8% | 2025-04-07 | 1.45 | 607 | 51% | +20.3% | +0.3% | 14% | 1% | 118 / 164 | 18.2 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +35.4% | -29.3% | 2025-04-07 | 1.44 | 607 | 50% | +19.8% | +0.1% | 14% | 1% | 118 / 164 | 18.2 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +43.8% | -29.4% | 2023-10-27 | 1.54 | 607 | 51% | +20.3% | +0.3% | 14% | 1% | 118 / 164 | 18.2 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +42.7% | -30.7% | 2023-10-27 | 1.52 | 607 | 50% | +19.8% | +0.1% | 14% | 1% | 118 / 164 | 18.2 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +31.3% | -30.1% | 2026-11-20 | 1.26 | 508 | 50% | +17.2% | -0.1% | 13% | 1% | 137 / 176 | 16.3 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +30.2% | -27.9% | 2025-04-07 | 1.28 | 508 | 50% | +17.2% | -0.1% | 13% | 1% | 137 / 176 | 16.3 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +27.7% | -29.8% | 2025-04-07 | 1.20 | 516 | 48% | +13.0% | -1.1% | 11% | 0% | 122 / 159 | 15.0 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +29.1% | -34.2% | 2026-12-14 | 1.13 | 407 | 47% | +13.5% | -1.7% | 10% | 1% | 119 / 158 | 11.8 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +28.3% | -30.6% | 2026-12-14 | 1.13 | 407 | 47% | +13.5% | -1.7% | 10% | 1% | 119 / 158 | 11.8 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.2% | -34.3% | 2016-05-13 | 1.07 | 387 | 48% | +11.1% | -1.3% | 10% | 1% | 119 / 153 | 10.9 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | drift | storm | +31.9% | -29.7% | 2026-11-20 | 1.25 | 445 | 51% | +19.9% | +0.4% | 14% | 1% | 153 / 199 | 16.1 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +30.5% | -27.5% | 2026-11-20 | 1.26 | 445 | 51% | +19.9% | +0.4% | 14% | 1% | 153 / 199 | 16.1 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +29.2% | -28.4% | 2025-04-07 | 1.20 | 454 | 50% | +16.6% | +0.0% | 13% | 1% | 151 / 180 | 14.9 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.9% | -27.2% | 2018-12-24 | 1.22 | 445 | 51% | +19.9% | +0.4% | 14% | 1% | 153 / 199 | 16.1 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +23.0% | -32.4% | 2019-03-06 | 1.10 | 445 | 51% | +19.9% | +0.4% | 14% | 1% | 153 / 199 | 16.1 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +28.1% | -29.1% | 2022-03-08 | 1.23 | 445 | 51% | +19.9% | +0.4% | 14% | 1% | 153 / 199 | 16.1 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +32.7% | -31.7% | 2022-06-13 | 1.24 | 445 | 51% | +19.9% | +0.4% | 14% | 1% | 153 / 199 | 16.1 | 25 |
| Db10x5.Q100x50.U75x100.Dn30 | daily | Caution/Exit | drift | storm | +27.5% | -40.4% | 2026-11-20 | 1.16 | 943 | 36% | +7.5% | -2.8% | 7% | 0% | 57 / 94 | 16.2 | 26 |
| Db10x5.Q100x50.U75x100.Dn30 | daily | Caution/Exit | monthly EW | storm | +26.8% | -38.5% | 2026-11-20 | 1.17 | 943 | 36% | +7.5% | -2.8% | 7% | 0% | 57 / 94 | 16.2 | 26 |
| Db10x5.Q100x50.U75x100.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.7% | -37.4% | 2026-11-20 | 1.14 | 834 | 38% | +7.8% | -2.4% | 7% | 0% | 75 / 101 | 15.4 | 26 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.3% | -27.8% | 2025-04-07 | 1.22 | 543 | 44% | +12.7% | -2.4% | 11% | 0% | 100 / 143 | 14.2 | 26 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +29.4% | -26.3% | 2025-04-07 | 1.26 | 543 | 44% | +12.7% | -2.4% | 11% | 0% | 100 / 143 | 14.2 | 26 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.1% | -29.5% | 2020-04-09 | 1.13 | 489 | 43% | +10.0% | -3.1% | 10% | 0% | 99 / 141 | 12.6 | 26 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +30.7% | -27.3% | 2025-04-07 | 1.25 | 452 | 49% | +17.0% | -0.5% | 13% | 1% | 126 / 173 | 14.3 | 26 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +30.4% | -25.5% | 2025-04-07 | 1.30 | 452 | 49% | +17.0% | -0.5% | 13% | 1% | 126 / 173 | 14.3 | 26 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +30.1% | -27.1% | 2025-04-07 | 1.29 | 452 | 50% | +16.9% | -0.1% | 12% | 1% | 126 / 173 | 14.3 | 26 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -28.0% | 2026-11-20 | 1.14 | 426 | 46% | +11.9% | -1.9% | 11% | 0% | 118 / 159 | 12.4 | 26 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +26.6% | -26.1% | 2018-12-24 | 1.26 | 452 | 49% | +17.0% | -0.5% | 13% | 1% | 126 / 173 | 14.3 | 26 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +22.6% | -33.2% | 2019-10-08 | 1.13 | 452 | 49% | +17.0% | -0.5% | 13% | 1% | 126 / 173 | 14.3 | 26 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +28.2% | -29.9% | 2022-06-13 | 1.28 | 452 | 49% | +17.0% | -0.5% | 13% | 1% | 126 / 173 | 14.3 | 26 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +33.1% | -36.5% | 2020-03-19 | 1.28 | 452 | 49% | +17.0% | -0.5% | 13% | 1% | 126 / 173 | 14.3 | 26 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +35.0% | -26.3% | 2025-04-07 | 1.46 | 638 | 50% | +20.0% | +0.2% | 14% | 1% | 120 / 165 | 19.3 | 26 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +34.9% | -27.8% | 2025-04-07 | 1.46 | 638 | 51% | +19.5% | +0.4% | 14% | 1% | 120 / 165 | 19.3 | 26 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +42.7% | -29.7% | 2023-10-27 | 1.54 | 638 | 50% | +20.0% | +0.2% | 14% | 1% | 120 / 165 | 19.3 | 26 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +41.7% | -30.3% | 2023-10-27 | 1.52 | 638 | 51% | +19.5% | +0.4% | 14% | 1% | 120 / 165 | 19.3 | 26 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +30.7% | -29.5% | 2026-11-20 | 1.27 | 534 | 50% | +16.9% | -0.3% | 13% | 1% | 137 / 177 | 17.2 | 26 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +29.6% | -26.6% | 2025-04-07 | 1.29 | 534 | 50% | +16.9% | -0.3% | 13% | 1% | 137 / 177 | 17.2 | 26 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.9% | -28.4% | 2025-04-07 | 1.21 | 543 | 48% | +12.9% | -1.1% | 11% | 1% | 124 / 161 | 15.9 | 26 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.6% | -34.1% | 2026-12-14 | 1.10 | 426 | 46% | +12.8% | -2.3% | 9% | 1% | 118 / 156 | 12.2 | 26 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.9% | -29.8% | 2026-12-14 | 1.11 | 426 | 46% | +12.8% | -2.3% | 9% | 1% | 118 / 156 | 12.2 | 26 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.1% | -34.1% | 2016-05-06 | 1.05 | 405 | 47% | +10.6% | -1.6% | 10% | 0% | 118 / 152 | 11.3 | 26 |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | drift | storm | +30.7% | -30.4% | 2026-11-20 | 1.26 | 473 | 51% | +19.9% | +0.6% | 14% | 1% | 153 / 200 | 17.3 | 26 |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm | +29.5% | -28.0% | 2026-11-20 | 1.27 | 473 | 51% | +19.9% | +0.6% | 14% | 1% | 153 / 200 | 17.3 | 26 |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.1% | -28.8% | 2026-11-20 | 1.21 | 481 | 50% | +16.8% | +0.0% | 13% | 1% | 151 / 182 | 16.0 | 26 |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.9% | -27.1% | 2018-12-24 | 1.23 | 473 | 51% | +19.9% | +0.6% | 14% | 1% | 153 / 200 | 17.3 | 26 |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.0% | -32.3% | 2019-03-06 | 1.10 | 473 | 51% | +19.9% | +0.6% | 14% | 1% | 153 / 200 | 17.3 | 26 |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +27.2% | -29.2% | 2022-03-08 | 1.24 | 473 | 51% | +19.9% | +0.6% | 14% | 1% | 153 / 200 | 17.3 | 26 |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | none | +31.7% | -32.1% | 2020-03-18 | 1.24 | 473 | 51% | +19.9% | +0.6% | 14% | 1% | 153 / 200 | 17.3 | 26 |
| Db10x3.Q100x33.U75x100.Dn30 | daily | Caution/Exit | drift | storm | +27.8% | -38.5% | 2026-11-25 | 1.15 | 913 | 36% | +7.6% | -2.8% | 7% | 0% | 56 / 94 | 15.6 | 25 |
| Db10x3.Q100x33.U75x100.Dn30 | daily | Caution/Exit | monthly EW | storm | +27.1% | -37.0% | 2026-11-25 | 1.15 | 913 | 36% | +7.6% | -2.8% | 7% | 0% | 56 / 94 | 15.6 | 25 |
| Db10x3.Q100x33.U75x100.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.1% | -33.7% | 2026-11-25 | 1.13 | 804 | 38% | +7.8% | -2.4% | 7% | 0% | 73 / 101 | 14.8 | 25 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.7% | -29.9% | 2026-11-20 | 1.21 | 529 | 44% | +12.7% | -2.3% | 11% | 0% | 100 / 142 | 13.7 | 25 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +29.7% | -27.1% | 2026-11-20 | 1.25 | 529 | 44% | +12.7% | -2.3% | 11% | 0% | 100 / 142 | 13.7 | 25 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.4% | -29.3% | 2020-04-09 | 1.11 | 470 | 43% | +10.0% | -3.1% | 10% | 0% | 99 / 141 | 12.1 | 25 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +31.1% | -28.0% | 2026-11-20 | 1.24 | 437 | 49% | +17.2% | -0.4% | 13% | 1% | 126 / 173 | 13.8 | 25 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +30.8% | -25.6% | 2025-04-07 | 1.29 | 437 | 49% | +17.2% | -0.4% | 13% | 1% | 126 / 173 | 13.8 | 25 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +30.5% | -27.3% | 2025-04-07 | 1.27 | 437 | 50% | +17.2% | -0.2% | 12% | 1% | 126 / 173 | 13.8 | 25 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.5% | -27.1% | 2025-04-07 | 1.14 | 409 | 46% | +11.9% | -1.8% | 11% | 0% | 118 / 159 | 11.9 | 25 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +27.2% | -26.1% | 2018-12-24 | 1.25 | 437 | 49% | +17.2% | -0.4% | 13% | 1% | 126 / 173 | 13.8 | 25 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +23.3% | -32.4% | 2019-10-08 | 1.13 | 437 | 49% | +17.2% | -0.4% | 13% | 1% | 126 / 173 | 13.8 | 25 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +28.2% | -29.6% | 2022-06-13 | 1.25 | 437 | 49% | +17.2% | -0.4% | 13% | 1% | 126 / 173 | 13.8 | 25 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +32.9% | -36.6% | 2020-03-19 | 1.25 | 437 | 49% | +17.2% | -0.4% | 13% | 1% | 126 / 173 | 13.8 | 25 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +35.5% | -26.4% | 2025-04-07 | 1.46 | 617 | 51% | +20.4% | +0.3% | 14% | 1% | 119 / 166 | 18.7 | 25 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +35.3% | -27.9% | 2025-04-07 | 1.45 | 617 | 51% | +19.9% | +0.5% | 14% | 1% | 119 / 166 | 18.7 | 25 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +43.7% | -28.4% | 2023-10-27 | 1.56 | 617 | 51% | +20.4% | +0.3% | 14% | 1% | 119 / 166 | 18.7 | 25 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +42.7% | -29.7% | 2023-10-27 | 1.53 | 617 | 51% | +19.9% | +0.5% | 14% | 1% | 119 / 166 | 18.7 | 25 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +30.8% | -28.5% | 2025-04-07 | 1.26 | 515 | 50% | +17.4% | +0.0% | 13% | 1% | 141 / 177 | 16.7 | 25 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +29.7% | -26.9% | 2018-12-24 | 1.28 | 515 | 50% | +17.4% | +0.0% | 13% | 1% | 141 / 177 | 16.7 | 25 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +27.2% | -28.4% | 2025-04-07 | 1.20 | 525 | 48% | +13.0% | -1.0% | 11% | 0% | 123 / 160 | 15.4 | 25 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +28.8% | -33.7% | 2026-12-14 | 1.12 | 415 | 46% | +13.3% | -2.1% | 10% | 1% | 118 / 157 | 12.0 | 25 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +28.0% | -30.1% | 2026-12-14 | 1.13 | 415 | 46% | +13.3% | -2.1% | 10% | 1% | 118 / 157 | 12.0 | 25 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.0% | -34.3% | 2016-05-13 | 1.06 | 393 | 48% | +11.1% | -1.4% | 10% | 1% | 118 / 153 | 11.1 | 25 |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | Caution/Exit | drift | storm | +31.3% | -28.5% | 2025-04-07 | 1.25 | 455 | 51% | +20.5% | +0.6% | 14% | 1% | 153 / 201 | 16.7 | 25 |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm | +30.1% | -26.6% | 2025-04-07 | 1.26 | 455 | 51% | +20.5% | +0.6% | 14% | 1% | 153 / 201 | 16.7 | 25 |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.4% | -28.3% | 2018-12-24 | 1.19 | 463 | 50% | +17.0% | +0.0% | 13% | 1% | 151 / 182 | 15.3 | 25 |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.5% | -27.5% | 2018-12-24 | 1.22 | 455 | 51% | +20.5% | +0.6% | 14% | 1% | 153 / 201 | 16.7 | 25 |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.6% | -32.8% | 2019-03-06 | 1.10 | 455 | 51% | +20.5% | +0.6% | 14% | 1% | 153 / 201 | 16.7 | 25 |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +27.7% | -29.1% | 2022-03-08 | 1.23 | 455 | 51% | +20.5% | +0.6% | 14% | 1% | 153 / 201 | 16.7 | 25 |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | none | +32.2% | -31.7% | 2020-03-18 | 1.24 | 455 | 51% | +20.5% | +0.6% | 14% | 1% | 153 / 201 | 16.7 | 25 |
| Db8.Q75.Dn30 | daily | Caution/Exit | drift | storm | +28.7% | -35.9% | 2026-11-25 | 1.23 | 967 | 38% | +8.6% | -2.7% | 8% | 0% | 58 / 96 | 16.9 | 27 |
| Db8.Q75.Dn30 | daily | Caution/Exit | monthly EW | storm | +27.8% | -33.3% | 2026-11-25 | 1.24 | 967 | 38% | +8.6% | -2.7% | 8% | 0% | 58 / 96 | 16.9 | 27 |
| Db8.Q75.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +27.9% | -31.2% | 2026-11-25 | 1.24 | 843 | 40% | +9.1% | -2.0% | 8% | 0% | 76 / 104 | 16.0 | 27 |
| Db8.Q75.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +33.0% | -33.0% | 2023-02-24 | 1.36 | 566 | 45% | +15.4% | -2.1% | 13% | 1% | 102 / 144 | 14.9 | 27 |
| Db8.Q75.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +32.3% | -32.3% | 2023-02-24 | 1.38 | 566 | 45% | +15.4% | -2.1% | 13% | 1% | 102 / 144 | 14.9 | 27 |
| Db8.Q75.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +29.3% | -32.6% | 2023-03-13 | 1.28 | 509 | 44% | +11.9% | -2.9% | 11% | 0% | 102 / 143 | 13.3 | 27 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +32.6% | -28.9% | 2023-02-24 | 1.35 | 474 | 49% | +18.7% | -0.3% | 14% | 2% | 133 / 176 | 15.3 | 27 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +32.0% | -28.0% | 2023-02-24 | 1.39 | 474 | 49% | +18.7% | -0.3% | 14% | 2% | 133 / 176 | 15.3 | 27 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +31.5% | -31.1% | 2023-03-13 | 1.37 | 474 | 49% | +18.5% | -0.7% | 14% | 2% | 133 / 176 | 15.3 | 27 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +28.9% | -31.4% | 2023-10-26 | 1.27 | 445 | 47% | +13.8% | -2.1% | 12% | 1% | 126 / 164 | 13.4 | 27 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +28.5% | -28.0% | 2023-02-24 | 1.36 | 474 | 49% | +18.7% | -0.3% | 14% | 2% | 133 / 176 | 15.3 | 27 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +24.7% | -32.6% | 2019-10-02 | 1.25 | 474 | 49% | +18.7% | -0.3% | 14% | 2% | 133 / 176 | 15.3 | 27 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +30.7% | -29.0% | 2018-12-24 | 1.41 | 474 | 49% | +18.7% | -0.3% | 14% | 2% | 133 / 176 | 15.3 | 27 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +35.8% | -36.1% | 2020-03-23 | 1.39 | 474 | 49% | +18.7% | -0.3% | 14% | 2% | 133 / 176 | 15.3 | 27 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +35.5% | -27.2% | 2025-04-07 | 1.53 | 673 | 51% | +20.8% | +0.2% | 14% | 1% | 127 / 168 | 20.6 | 27 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +35.5% | -28.3% | 2025-04-07 | 1.52 | 673 | 51% | +20.3% | +0.2% | 14% | 1% | 127 / 168 | 20.6 | 27 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +42.8% | -30.2% | 2023-10-26 | 1.60 | 673 | 51% | +20.8% | +0.2% | 14% | 1% | 127 / 168 | 20.6 | 27 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +42.1% | -31.1% | 2023-10-26 | 1.58 | 673 | 51% | +20.3% | +0.2% | 14% | 1% | 127 / 168 | 20.6 | 27 |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +31.8% | -29.0% | 2018-12-24 | 1.33 | 564 | 48% | +18.1% | -0.8% | 14% | 2% | 134 / 177 | 18.2 | 27 |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +30.3% | -28.4% | 2018-12-24 | 1.34 | 564 | 48% | +18.1% | -0.8% | 14% | 2% | 134 / 177 | 18.2 | 27 |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +28.9% | -28.0% | 2023-03-13 | 1.29 | 569 | 47% | +14.4% | -1.6% | 12% | 1% | 126 / 163 | 16.9 | 27 |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.9% | -32.5% | 2023-03-13 | 1.13 | 442 | 47% | +14.5% | -1.8% | 11% | 1% | 118 / 157 | 12.8 | 27 |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +27.4% | -31.9% | 2023-03-13 | 1.15 | 442 | 47% | +14.5% | -1.8% | 11% | 1% | 118 / 157 | 12.8 | 27 |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +27.1% | -30.3% | 2016-05-05 | 1.12 | 420 | 48% | +12.7% | -1.2% | 11% | 1% | 118 / 153 | 11.9 | 27 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | drift | storm | +32.5% | -28.1% | 2025-04-07 | 1.34 | 494 | 49% | +20.8% | -0.1% | 14% | 2% | 153 / 196 | 17.6 | 27 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | storm | +30.8% | -26.9% | 2023-03-13 | 1.34 | 494 | 49% | +20.8% | -0.1% | 14% | 2% | 153 / 196 | 17.6 | 27 |
| Db8.Q75.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +30.8% | -30.7% | 2023-03-13 | 1.31 | 504 | 48% | +18.5% | -0.6% | 13% | 1% | 149 / 180 | 16.5 | 27 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +27.2% | -28.0% | 2018-12-24 | 1.31 | 494 | 49% | +20.8% | -0.1% | 14% | 2% | 153 / 196 | 17.6 | 27 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +23.4% | -31.1% | 2019-03-06 | 1.19 | 494 | 49% | +20.8% | -0.1% | 14% | 2% | 153 / 196 | 17.6 | 27 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +28.7% | -29.2% | 2018-12-24 | 1.32 | 494 | 49% | +20.8% | -0.1% | 14% | 2% | 153 / 196 | 17.6 | 27 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | none | +33.3% | -33.2% | 2022-06-13 | 1.31 | 494 | 49% | +20.8% | -0.1% | 14% | 2% | 153 / 196 | 17.6 | 27 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit | drift | storm | +30.3% | -40.7% | 2026-11-25 | 1.24 | 924 | 37% | +8.7% | -2.8% | 8% | 0% | 54 / 93 | 15.7 | 26 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +28.9% | -39.1% | 2026-11-25 | 1.23 | 924 | 37% | +8.7% | -2.8% | 8% | 0% | 54 / 93 | 15.7 | 26 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +29.1% | -36.7% | 2026-11-25 | 1.23 | 796 | 40% | +9.3% | -2.3% | 8% | 0% | 75 / 103 | 14.9 | 26 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +34.4% | -33.6% | 2023-02-22 | 1.36 | 536 | 45% | +15.3% | -2.2% | 13% | 1% | 99 / 142 | 13.9 | 26 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +33.6% | -32.9% | 2023-02-22 | 1.38 | 536 | 45% | +15.3% | -2.2% | 13% | 1% | 99 / 142 | 13.9 | 26 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +30.8% | -31.6% | 2023-03-13 | 1.29 | 476 | 44% | +11.8% | -2.7% | 11% | 0% | 101 / 141 | 12.3 | 26 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +34.0% | -29.9% | 2023-02-22 | 1.35 | 438 | 49% | +19.2% | -0.3% | 15% | 2% | 132 / 175 | 14.0 | 26 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +33.2% | -28.8% | 2023-02-24 | 1.39 | 438 | 49% | +19.2% | -0.3% | 15% | 2% | 132 / 175 | 14.0 | 26 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +33.0% | -30.4% | 2023-02-22 | 1.38 | 438 | 49% | +19.1% | -0.5% | 14% | 2% | 132 / 175 | 14.0 | 26 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +30.6% | -28.6% | 2023-03-13 | 1.29 | 411 | 47% | +14.3% | -1.9% | 13% | 0% | 126 / 163 | 12.2 | 26 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +29.4% | -28.8% | 2023-02-24 | 1.35 | 438 | 49% | +19.2% | -0.3% | 15% | 2% | 132 / 175 | 14.0 | 26 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +25.4% | -32.3% | 2019-03-06 | 1.23 | 438 | 49% | +19.2% | -0.3% | 15% | 2% | 132 / 175 | 14.0 | 26 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +31.7% | -29.2% | 2022-02-22 | 1.40 | 438 | 49% | +19.2% | -0.3% | 15% | 2% | 132 / 175 | 14.0 | 26 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +37.2% | -35.8% | 2020-03-23 | 1.40 | 438 | 49% | +19.2% | -0.3% | 15% | 2% | 132 / 175 | 14.0 | 26 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +36.7% | -27.3% | 2025-04-07 | 1.53 | 629 | 51% | +21.7% | +0.4% | 15% | 1% | 128 / 168 | 19.3 | 26 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +37.1% | -28.4% | 2025-04-07 | 1.54 | 629 | 51% | +21.1% | +0.5% | 15% | 1% | 128 / 168 | 19.3 | 26 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +44.8% | -27.3% | 2025-04-07 | 1.62 | 629 | 51% | +21.7% | +0.4% | 15% | 1% | 128 / 168 | 19.3 | 26 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +44.6% | -28.4% | 2025-04-07 | 1.62 | 629 | 51% | +21.1% | +0.5% | 15% | 1% | 128 / 168 | 19.3 | 26 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +33.1% | -30.6% | 2026-11-20 | 1.32 | 522 | 48% | +18.7% | -0.8% | 14% | 2% | 134 / 176 | 16.8 | 26 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +31.2% | -28.3% | 2025-04-07 | 1.32 | 522 | 48% | +18.7% | -0.8% | 14% | 2% | 134 / 176 | 16.8 | 26 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +29.6% | -29.3% | 2025-04-07 | 1.27 | 528 | 47% | +14.9% | -1.6% | 12% | 1% | 126 / 161 | 15.5 | 26 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +31.9% | -33.8% | 2026-11-23 | 1.21 | 417 | 47% | +16.5% | -1.7% | 12% | 1% | 117 / 158 | 12.1 | 26 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +30.8% | -31.8% | 2023-03-13 | 1.21 | 417 | 47% | +16.5% | -1.7% | 12% | 1% | 117 / 158 | 12.1 | 26 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +30.5% | -31.6% | 2016-04-05 | 1.19 | 395 | 49% | +14.1% | -0.7% | 12% | 1% | 117 / 154 | 11.2 | 26 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | drift | storm | +34.3% | -29.5% | 2023-03-13 | 1.36 | 452 | 51% | +22.7% | +0.7% | 15% | 1% | 153 / 200 | 16.5 | 26 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +32.4% | -28.6% | 2023-03-13 | 1.35 | 452 | 51% | +22.7% | +0.7% | 15% | 1% | 153 / 200 | 16.5 | 26 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +32.3% | -31.7% | 2023-03-13 | 1.32 | 461 | 49% | +20.1% | +0.0% | 15% | 1% | 149 / 182 | 15.3 | 26 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +28.7% | -27.5% | 2018-12-24 | 1.32 | 452 | 51% | +22.7% | +0.7% | 15% | 1% | 153 / 200 | 16.5 | 26 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +24.7% | -30.8% | 2019-03-06 | 1.20 | 452 | 51% | +22.7% | +0.7% | 15% | 1% | 153 / 200 | 16.5 | 26 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +30.0% | -30.4% | 2022-06-13 | 1.33 | 452 | 51% | +22.7% | +0.7% | 15% | 1% | 153 / 200 | 16.5 | 26 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +34.9% | -34.1% | 2022-06-13 | 1.33 | 452 | 51% | +22.7% | +0.7% | 15% | 1% | 153 / 200 | 16.5 | 26 |
| S&P 500 | | | | | +12.3% | -33.9% | 2020-03-23 | 0.78 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db10.U75.Dn30 | Ab10.U75.An30 | Db10x5.Q100x50.U75x50.Dn30 | Db10x5.Q100x50.U75x100.Dn30 | Db10x3.Q100x33.U75x100.Dn30 | Db8.Q75.Dn30 | Db8x4.Q75x50.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +19.3% | +16.2% | +16.2% | +16.2% | +18.0% | +18.1% | +46.1% | +38.1% | +13.4% |
| 2013 | +44.5% | +53.4% | +53.4% | +53.4% | +50.1% | +51.6% | +55.4% | +62.6% | +29.6% |
| 2014 | +14.1% | +15.6% | +15.5% | +15.6% | +15.3% | +15.6% | +20.7% | +24.3% | +11.4% |
| 2015 | +24.6% | +20.0% | +22.6% | +20.0% | +22.1% | +22.1% | +24.5% | +23.8% | -0.7% |
| 2016 | +7.8% | +2.0% | +12.7% | +2.5% | +6.7% | +3.3% | +8.2% | +13.1% | +9.5% |
| 2017 | +64.3% | +60.7% | +65.9% | +60.4% | +59.8% | +59.5% | +83.6% | +81.3% | +19.4% |
| 2018 | +6.5% | +28.3% | +28.0% | +26.7% | +23.0% | +25.0% | +16.5% | +16.8% | -6.2% |
| 2019 | +51.5% | +42.8% | +33.6% | +30.5% | +27.9% | +29.3% | +45.3% | +48.7% | +28.9% |
| 2020 | +65.2% | +86.1% | +85.7% | +91.3% | +89.7% | +80.8% | +118.8% | +117.5% | +16.3% |
| 2021 | +35.8% | +51.9% | +51.5% | +61.9% | +66.5% | +63.8% | +35.8% | +41.0% | +26.9% |
| 2022 | -16.2% | -15.8% | -15.4% | -15.4% | -15.8% | -15.5% | -16.4% | -16.8% | -19.4% |
| 2023 | +23.5% | +38.5% | +38.2% | +42.6% | +38.2% | +44.2% | +24.4% | +30.1% | +24.2% |
| 2024 | +38.7% | +43.7% | +45.4% | +47.0% | +46.5% | +48.8% | +37.1% | +33.9% | +23.3% |
| 2025 | +29.9% | +24.6% | +27.4% | +28.3% | +28.8% | +27.6% | +19.8% | +21.9% | +16.4% |
| 2026 | +3.9% | +14.4% | +15.7% | +19.3% | +15.2% | +21.4% | +10.7% | +10.6% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db10.U75.Dn30 | Ab10.U75.An30 | Db10x5.Q100x50.U75x50.Dn30 | Db10x5.Q100x50.U75x100.Dn30 | Db10x3.Q100x33.U75x100.Dn30 | Db8.Q75.Dn30 | Db8x4.Q75x50.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +13.3% | +6.3% | +6.3% | +6.3% | +7.2% | +6.8% | +32.3% | +28.5% | +13.4% |
| 2013 | +46.8% | +65.5% | +65.5% | +65.5% | +62.7% | +64.8% | +53.6% | +58.9% | +29.6% |
| 2014 | +17.8% | +16.2% | +16.2% | +16.2% | +14.2% | +16.2% | +16.9% | +20.0% | +11.4% |
| 2015 | +23.4% | +18.3% | +21.4% | +18.3% | +19.9% | +19.7% | +21.0% | +20.3% | -0.7% |
| 2016 | +1.7% | +2.3% | +11.5% | +5.7% | +6.6% | +3.8% | +13.1% | +13.7% | +9.5% |
| 2017 | +59.0% | +61.6% | +64.4% | +57.3% | +59.5% | +59.2% | +77.5% | +78.7% | +19.4% |
| 2018 | +5.0% | +22.7% | +24.3% | +23.6% | +20.0% | +21.4% | +16.3% | +15.4% | -6.2% |
| 2019 | +55.7% | +52.1% | +45.6% | +43.9% | +45.3% | +42.4% | +53.5% | +57.5% | +28.9% |
| 2020 | +74.7% | +88.4% | +81.7% | +94.8% | +93.5% | +89.0% | +112.4% | +113.0% | +16.3% |
| 2021 | +27.7% | +39.0% | +38.2% | +39.9% | +44.9% | +41.9% | +28.7% | +30.7% | +26.9% |
| 2022 | -16.2% | -15.7% | -16.3% | -15.5% | -15.8% | -15.5% | -16.9% | -17.3% | -19.4% |
| 2023 | +22.3% | +45.1% | +41.1% | +46.1% | +40.7% | +43.1% | +28.8% | +31.4% | +24.2% |
| 2024 | +44.5% | +47.7% | +46.2% | +48.7% | +49.0% | +48.7% | +45.7% | +54.0% | +23.3% |
| 2025 | +30.4% | +25.6% | +26.9% | +34.0% | +29.9% | +31.3% | +24.4% | +28.3% | +16.4% |
| 2026 | +6.4% | +3.5% | -3.5% | +13.7% | +6.7% | +16.4% | +2.8% | +3.5% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db10.U75.Dn30 | Ab10.U75.An30 | Db10x5.Q100x50.U75x50.Dn30 | Db10x5.Q100x50.U75x100.Dn30 | Db10x3.Q100x33.U75x100.Dn30 | Db8.Q75.Dn30 | Db8x4.Q75x50.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +19.7% | +16.7% | +16.7% | +16.7% | +18.4% | +18.5% | +47.0% | +39.6% | +13.4% |
| 2013 | +46.6% | +54.6% | +54.6% | +54.6% | +51.2% | +52.8% | +60.2% | +67.9% | +29.6% |
| 2014 | +18.5% | +24.3% | +24.0% | +24.3% | +23.7% | +24.3% | +28.9% | +35.1% | +11.4% |
| 2015 | +25.8% | +22.1% | +24.5% | +22.1% | +24.0% | +24.0% | +27.4% | +27.4% | -0.7% |
| 2016 | +5.7% | -0.4% | +10.5% | +0.2% | +4.9% | +1.4% | +6.2% | +10.9% | +9.5% |
| 2017 | +65.7% | +61.6% | +69.0% | +61.5% | +60.8% | +60.7% | +83.6% | +81.4% | +19.4% |
| 2018 | +6.6% | +29.3% | +28.1% | +28.0% | +24.4% | +26.4% | +17.8% | +18.6% | -6.2% |
| 2019 | +50.9% | +43.2% | +31.7% | +28.5% | +26.1% | +27.6% | +43.7% | +46.9% | +28.9% |
| 2020 | +69.7% | +92.3% | +90.5% | +97.9% | +95.8% | +86.7% | +125.3% | +123.5% | +16.3% |
| 2021 | +36.1% | +50.9% | +50.4% | +61.3% | +64.0% | +62.6% | +34.8% | +39.2% | +26.9% |
| 2022 | -16.3% | -16.1% | -15.7% | -15.6% | -15.9% | -15.7% | -16.8% | -17.3% | -19.4% |
| 2023 | +21.9% | +37.8% | +37.4% | +41.4% | +37.0% | +42.7% | +22.9% | +27.9% | +24.2% |
| 2024 | +40.0% | +39.8% | +41.5% | +42.8% | +42.4% | +44.5% | +35.7% | +33.0% | +23.3% |
| 2025 | +28.3% | +21.8% | +24.8% | +26.3% | +26.8% | +25.7% | +17.1% | +19.4% | +16.4% |
| 2026 | +2.5% | +13.3% | +15.2% | +17.4% | +13.9% | +19.1% | +9.9% | +9.8% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +61.8% | +110.3% | +19.5% | +59.3% |  | +62.7% |
| G15.Q75.G67 | daily | monthly EW | storm | +62.5% | +107.2% | +21.0% | +57.5% |  | +62.0% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +55.2% | +117.3% | +22.3% | +54.5% |  | +62.3% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +57.1% | +113.4% | +22.7% | +54.0% |  | +61.8% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +62.4% | +110.8% | +22.9% | +54.5% |  | +62.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +62.9% | +106.3% | +24.5% | +54.3% |  | +62.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +59.8% | +105.0% | +24.6% | +52.9% |  | +60.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +68.6% | +101.5% | +25.7% | +50.0% |  | +61.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +68.3% | +106.9% | +25.5% | +50.7% |  | +62.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +60.3% | +106.4% | +22.8% | +48.0% |  | +59.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +63.1% | +111.2% | +25.5% | +54.3% |  | +63.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +65.5% | +121.4% | +23.9% | +59.5% |  | +67.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +64.7% | +117.2% | +23.5% | +57.6% |  | +65.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +66.6% | +119.8% | +24.3% | +52.8% |  | +65.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +42.8% | +82.1% | +21.0% | +38.3% |  | +46.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +24.7% | +60.2% | +17.6% | +23.5% |  | +31.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +47.3% | +93.2% | +24.2% | +42.9% |  | +51.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +73.0% | +131.5% | +34.1% | +64.5% |  | +75.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +33.1% | +66.2% | +19.8% | +30.8% |  | +37.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +39.0% | +81.4% | +27.6% | +29.0% |  | +44.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +33.1% | +62.8% | +20.8% | +30.8% |  | +36.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +38.2% | +77.9% | +18.6% | +27.4% |  | +40.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +106.6% | +170.4% | +23.7% | +86.2% |  | +96.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +77.6% | +122.8% | +22.0% | +63.7% |  | +71.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +77.5% | +122.3% | +23.0% | +55.6% |  | +69.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +62.4% | +91.2% | +24.5% | +51.9% |  | +57.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +64.0% | +104.0% | +24.5% | +56.7% |  | +62.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +90.5% | +135.7% | +24.5% | +77.9% |  | +82.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +65.4% | +117.2% | +24.5% | +61.7% |  | +67.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +92.1% | +150.3% | +24.5% | +83.2% |  | +87.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +94.7% | +154.4% | +24.5% | +84.7% |  | +89.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +68.6% | +119.7% | +24.5% | +52.6% |  | +66.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +97.4% | +148.2% | +24.5% | +71.1% |  | +85.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +97.7% | +166.0% | +24.5% | +71.4% |  | +89.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +101.7% | +169.1% | +24.5% | +77.3% |  | +93.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +62.9% | +106.3% | +23.8% | +54.3% |  | +61.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +106.6% | +170.4% | +23.8% | +86.2% |  | +96.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +106.6% | +170.4% | +24.5% | +86.2% |  | +96.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +62.9% | +106.3% | +23.7% | +54.3% |  | +61.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +62.9% | +106.3% | +48.6% | +54.3% |  | +68.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +62.9% | +106.3% | +19.9% | +54.3% |  | +60.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +62.9% | +106.3% | +23.7% | +54.3% |  | +61.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +62.9% | +106.3% | +46.1% | +54.3% |  | +67.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +62.9% | +106.3% | +24.5% | +54.3% |  | +62.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +106.6% | +170.4% | +24.5% | +86.2% |  | +96.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +106.6% | +170.4% | +49.7% | +86.2% |  | +103.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +106.6% | +170.4% | +24.0% | +86.2% |  | +96.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +106.6% | +170.4% | +24.5% | +86.2% |  | +96.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +106.6% | +170.4% | +47.1% | +86.2% |  | +102.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +62.6% | +119.5% | +43.2% | +82.6% |  | +77.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +70.8% | +141.2% | +47.2% | +86.2% |  | +86.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +84.5% | +153.8% | +47.1% | +86.2% |  | +92.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +93.7% | +166.3% | +47.1% | +86.2% |  | +98.3% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +58.4% | +109.8% | +20.6% | +65.9% |  | +63.7% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +58.5% | +105.5% | +22.9% | +63.0% |  | +62.5% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +68.3% | +131.2% | +32.2% | +74.1% |  | +76.4% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +98.4% | +166.7% | +38.9% | +95.7% |  | +99.9% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +58.8% | +124.6% | +15.7% | +66.7% |  | +66.5% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +59.3% | +122.4% | +15.9% | +61.9% |  | +64.9% |
| G15.Q75.G67 | month-end | drift | storm | +64.4% | +126.6% | +21.3% | +59.2% |  | +67.9% |
| G15.Q75.G67 | month-end | monthly EW | storm | +64.6% | +119.0% | +23.2% | +55.0% |  | +65.4% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +42.4% | +89.5% | +19.3% | +38.8% |  | +47.5% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +22.8% | +63.3% | +15.4% | +24.0% |  | +31.4% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +45.9% | +103.6% | +24.8% | +43.3% |  | +54.4% |
| G15.Q75.G67 | month-end | monthly EW | none | +72.4% | +151.8% | +33.1% | +65.0% |  | +80.6% |
| Db10.U75.Dn30 | daily | drift | storm | +61.3% | +143.9% | +38.3% | +48.6% |  | +73.0% |
| Db10.U75.Dn30 | daily | monthly EW | storm | +62.2% | +139.1% | +38.7% | +47.1% |  | +71.8% |
| Db10.U75.Dn30 | daily, 3-day confirmation | drift | storm | +50.5% | +142.8% | +37.5% | +40.7% |  | +67.9% |
| Db10.U75.Dn30 | daily, 3-day confirmation | monthly EW | storm | +49.9% | +137.2% | +35.3% | +40.2% |  | +65.6% |
| Db10.U75.Dn30 | daily, 5-day confirmation | drift | storm | +54.5% | +141.9% | +39.5% | +43.3% |  | +69.8% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | storm | +53.9% | +137.1% | +40.1% | +43.3% |  | +68.6% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +51.6% | +130.6% | +42.0% | +42.6% |  | +66.7% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +34.1% | +103.1% | +34.0% | +28.6% |  | +49.9% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +16.4% | +73.1% | +27.9% | +15.1% |  | +33.1% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +38.3% | +114.7% | +37.1% | +32.6% |  | +55.7% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | none | +63.1% | +163.8% | +50.8% | +52.2% |  | +82.5% |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | drift | storm | +56.5% | +135.6% | +40.9% | +60.1% |  | +73.3% |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +55.3% | +130.4% | +42.9% | +55.0% |  | +70.9% |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +57.7% | +146.6% | +24.4% | +45.5% |  | +68.5% |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +55.9% | +143.7% | +24.1% | +44.1% |  | +66.9% |
| Db10.U75.Dn30 | month-end | drift | storm | +62.9% | +141.0% | +45.1% | +54.3% |  | +75.8% |
| Db10.U75.Dn30 | month-end | monthly EW | storm | +61.9% | +131.6% | +46.6% | +48.5% |  | +72.1% |
| Db10.U75.Dn30 | month-end | monthly EW | storm + trend half | +40.9% | +100.2% | +40.4% | +33.9% |  | +53.8% |
| Db10.U75.Dn30 | month-end | monthly EW | storm + trend out | +22.1% | +72.4% | +34.2% | +20.4% |  | +37.3% |
| Db10.U75.Dn30 | month-end | monthly EW | trend half | +44.6% | +114.2% | +47.1% | +38.3% |  | +61.0% |
| Db10.U75.Dn30 | month-end | monthly EW | none | +70.2% | +163.8% | +57.5% | +58.2% |  | +87.4% |
| Ab10.U75.An30 | daily | drift | storm | +50.5% | +135.7% | +34.7% | +48.7% |  | +67.4% |
| Ab10.U75.An30 | daily | monthly EW | storm | +52.2% | +131.1% | +34.4% | +45.7% |  | +65.9% |
| Ab10.U75.An30 | daily, 3-day confirmation | drift | storm | +34.2% | +138.8% | +32.7% | +43.5% |  | +62.3% |
| Ab10.U75.An30 | daily, 3-day confirmation | monthly EW | storm | +36.2% | +135.2% | +30.4% | +41.3% |  | +60.8% |
| Ab10.U75.An30 | daily, 5-day confirmation | drift | storm | +42.1% | +136.6% | +39.0% | +46.0% |  | +65.9% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm | +44.0% | +132.9% | +39.7% | +44.6% |  | +65.3% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +42.6% | +125.8% | +39.6% | +43.9% |  | +63.0% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm + trend half | +25.2% | +99.4% | +34.9% | +29.8% |  | +47.3% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm + trend out | +8.4% | +70.0% | +30.0% | +16.1% |  | +31.1% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | trend half | +29.3% | +110.8% | +36.6% | +33.7% |  | +52.6% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | none | +53.1% | +159.1% | +47.5% | +53.3% |  | +78.2% |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | drift | storm | +48.5% | +128.9% | +41.6% | +55.5% |  | +68.6% |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | monthly EW | storm | +49.0% | +124.1% | +43.4% | +52.7% |  | +67.3% |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +49.1% | +149.0% | +25.6% | +57.5% |  | +70.3% |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +49.7% | +146.3% | +25.6% | +54.7% |  | +69.1% |
| Ab10.U75.An30 | month-end | drift | storm | +53.9% | +133.3% | +41.5% | +51.3% |  | +70.0% |
| Ab10.U75.An30 | month-end | monthly EW | storm | +54.5% | +124.3% | +42.5% | +46.5% |  | +67.0% |
| Ab10.U75.An30 | month-end | monthly EW | storm + trend half | +34.6% | +94.1% | +37.5% | +32.4% |  | +49.7% |
| Ab10.U75.An30 | month-end | monthly EW | storm + trend out | +16.8% | +67.3% | +32.5% | +19.3% |  | +34.0% |
| Ab10.U75.An30 | month-end | monthly EW | trend half | +38.2% | +107.9% | +42.2% | +36.9% |  | +56.3% |
| Ab10.U75.An30 | month-end | monthly EW | none | +62.4% | +156.1% | +49.9% | +56.6% |  | +81.3% |
| Db10x5.Q100x50.U75x50.Dn30 | daily | drift | storm | +51.8% | +158.6% | +37.9% | +70.3% |  | +79.7% |
| Db10x5.Q100x50.U75x50.Dn30 | daily | monthly EW | storm | +53.4% | +154.5% | +38.6% | +66.6% |  | +78.3% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | drift | storm | +26.7% | +150.6% | +39.2% | +60.2% |  | +69.2% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +28.6% | +144.7% | +37.6% | +57.9% |  | +67.2% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | drift | storm | +38.5% | +147.9% | +42.9% | +61.6% |  | +72.7% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +40.4% | +143.1% | +44.1% | +60.3% |  | +72.0% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +39.1% | +136.1% | +44.4% | +59.7% |  | +69.8% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +22.3% | +107.9% | +38.0% | +43.3% |  | +52.9% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +6.1% | +76.9% | +32.0% | +27.6% |  | +35.6% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +26.1% | +119.8% | +39.4% | +47.6% |  | +58.2% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +48.9% | +170.5% | +52.9% | +69.8% |  | +85.5% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +45.7% | +146.3% | +44.9% | +79.9% |  | +79.2% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +46.2% | +139.4% | +46.8% | +74.9% |  | +76.8% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +43.5% | +152.7% | +26.2% | +72.7% |  | +73.8% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +42.6% | +149.2% | +26.5% | +66.0% |  | +71.1% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | drift | storm | +52.4% | +145.3% | +46.1% | +78.2% |  | +80.5% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | storm | +53.0% | +133.9% | +47.5% | +71.0% |  | +76.3% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | storm + trend half | +33.3% | +101.4% | +40.9% | +51.8% |  | +56.8% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | storm + trend out | +15.6% | +72.7% | +34.4% | +34.2% |  | +39.2% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | trend half | +36.8% | +115.7% | +46.3% | +57.1% |  | +64.0% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | none | +60.8% | +167.0% | +56.4% | +83.0% |  | +91.8% |
| Db10x5.Q100x50.U75x100.Dn30 | daily | drift | storm | +53.8% | +153.4% | +31.6% | +72.7% |  | +77.9% |
| Db10x5.Q100x50.U75x100.Dn30 | daily | monthly EW | storm | +55.2% | +149.4% | +31.6% | +68.2% |  | +76.1% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | drift | storm | +32.5% | +149.9% | +33.3% | +51.8% |  | +66.9% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | monthly EW | storm | +33.5% | +144.9% | +31.7% | +49.5% |  | +64.9% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | drift | storm | +35.8% | +146.9% | +38.5% | +53.5% |  | +68.7% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm | +37.5% | +143.3% | +39.7% | +51.8% |  | +68.1% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +36.1% | +136.3% | +41.6% | +51.7% |  | +66.4% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +19.8% | +108.1% | +33.3% | +35.6% |  | +49.2% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +3.9% | +77.0% | +27.0% | +20.6% |  | +32.1% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +23.5% | +120.0% | +40.9% | +39.5% |  | +56.0% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | none | +45.8% | +170.7% | +54.5% | +60.6% |  | +82.9% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | drift | storm | +49.7% | +143.0% | +38.6% | +73.8% |  | +76.3% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +49.7% | +137.3% | +40.4% | +67.5% |  | +73.7% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +48.6% | +152.7% | +19.6% | +76.8% |  | +74.4% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +47.7% | +149.3% | +19.6% | +70.7% |  | +71.8% |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | drift | storm | +54.1% | +147.8% | +41.0% | +69.3% |  | +78.1% |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm | +54.6% | +139.1% | +42.0% | +61.6% |  | +74.3% |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm + trend half | +34.7% | +105.9% | +36.0% | +43.7% |  | +55.1% |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm + trend out | +16.8% | +76.5% | +30.2% | +27.2% |  | +37.7% |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | monthly EW | trend half | +38.2% | +121.2% | +42.1% | +48.5% |  | +62.5% |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | monthly EW | none | +62.5% | +174.7% | +52.1% | +72.6% |  | +90.4% |
| Db10x3.Q100x33.U75x100.Dn30 | daily | drift | storm | +50.4% | +143.9% | +35.7% | +70.2% |  | +75.0% |
| Db10x3.Q100x33.U75x100.Dn30 | daily | monthly EW | storm | +52.1% | +139.2% | +36.2% | +66.4% |  | +73.5% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 3-day confirmation | drift | storm | +33.5% | +139.2% | +39.4% | +60.6% |  | +68.2% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 3-day confirmation | monthly EW | storm | +34.5% | +133.2% | +37.9% | +58.3% |  | +66.0% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | drift | storm | +37.4% | +138.6% | +44.2% | +58.3% |  | +69.7% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm | +39.0% | +134.2% | +45.6% | +57.0% |  | +69.0% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +37.8% | +128.3% | +47.0% | +56.3% |  | +67.4% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +21.1% | +100.7% | +39.4% | +40.8% |  | +50.5% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +5.0% | +71.0% | +33.2% | +25.6% |  | +33.7% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +24.9% | +112.1% | +40.8% | +44.8% |  | +55.7% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | none | +47.4% | +160.6% | +54.5% | +66.1% |  | +82.2% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation, list join | drift | storm | +43.5% | +136.3% | +41.9% | +76.4% |  | +74.5% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +43.9% | +130.1% | +43.7% | +71.2% |  | +72.2% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +46.1% | +149.0% | +23.4% | +77.4% |  | +74.0% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +45.4% | +145.0% | +23.4% | +70.5% |  | +71.1% |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | drift | storm | +50.5% | +143.0% | +43.4% | +73.3% |  | +77.6% |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | monthly EW | storm | +51.3% | +133.9% | +44.4% | +66.0% |  | +73.9% |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | monthly EW | storm + trend half | +31.8% | +101.6% | +38.4% | +47.7% |  | +54.9% |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | monthly EW | storm + trend out | +14.4% | +73.0% | +32.5% | +30.9% |  | +37.7% |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | monthly EW | trend half | +35.3% | +116.2% | +43.7% | +52.7% |  | +62.0% |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | monthly EW | none | +59.0% | +167.9% | +53.1% | +77.2% |  | +89.3% |
| Db8.Q75.Dn30 | daily | drift | storm | +61.4% | +160.2% | +25.7% | +47.1% |  | +73.6% |
| Db8.Q75.Dn30 | daily | monthly EW | storm | +63.5% | +158.5% | +27.5% | +45.4% |  | +73.7% |
| Db8.Q75.Dn30 | daily, 3-day confirmation | drift | storm | +54.6% | +185.6% | +25.6% | +39.9% |  | +76.4% |
| Db8.Q75.Dn30 | daily, 3-day confirmation | monthly EW | storm | +56.8% | +182.2% | +25.6% | +39.5% |  | +76.0% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | drift | storm | +55.5% | +174.7% | +24.0% | +41.9% |  | +74.0% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | storm | +57.2% | +169.8% | +25.5% | +42.1% |  | +73.6% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +54.3% | +165.3% | +23.7% | +41.0% |  | +71.1% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +37.4% | +131.8% | +21.0% | +26.9% |  | +54.3% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +19.7% | +98.4% | +16.6% | +12.9% |  | +36.9% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +42.1% | +148.5% | +26.2% | +31.1% |  | +62.0% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | none | +67.6% | +209.0% | +36.5% | +51.5% |  | +91.1% |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | drift | storm | +58.5% | +168.2% | +25.7% | +56.2% |  | +77.2% |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +59.6% | +162.7% | +28.0% | +51.8% |  | +75.5% |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +57.8% | +168.6% | +14.1% | +43.3% |  | +70.9% |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +60.5% | +166.6% | +14.1% | +43.1% |  | +71.1% |
| Db8.Q75.Dn30 | month-end | drift | storm | +63.1% | +167.4% | +28.0% | +55.8% |  | +78.6% |
| Db8.Q75.Dn30 | month-end | monthly EW | storm | +63.6% | +156.1% | +29.9% | +50.6% |  | +75.0% |
| Db8.Q75.Dn30 | month-end | monthly EW | storm + trend half | +41.2% | +118.7% | +26.1% | +34.1% |  | +55.0% |
| Db8.Q75.Dn30 | month-end | monthly EW | storm + trend out | +21.3% | +86.0% | +22.3% | +19.0% |  | +37.2% |
| Db8.Q75.Dn30 | month-end | monthly EW | trend half | +45.1% | +131.7% | +32.1% | +38.5% |  | +61.8% |
| Db8.Q75.Dn30 | month-end | monthly EW | none | +72.5% | +186.3% | +39.7% | +60.5% |  | +89.7% |
| Db8x4.Q75x50.Dn30 | daily | drift | storm | +61.5% | +161.5% | +27.2% | +50.4% |  | +75.1% |
| Db8x4.Q75x50.Dn30 | daily | monthly EW | storm | +63.7% | +160.3% | +28.5% | +47.2% |  | +74.9% |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | drift | storm | +57.7% | +177.0% | +27.2% | +41.7% |  | +75.9% |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +59.8% | +173.4% | +27.3% | +41.5% |  | +75.5% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | drift | storm | +59.0% | +165.3% | +29.0% | +41.3% |  | +73.7% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +60.8% | +160.8% | +31.3% | +41.2% |  | +73.5% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +58.7% | +155.9% | +32.5% | +39.7% |  | +71.7% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +40.6% | +124.1% | +26.5% | +25.1% |  | +54.1% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +22.5% | +91.7% | +21.7% | +10.5% |  | +36.6% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +45.4% | +140.2% | +31.5% | +29.0% |  | +61.5% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +71.5% | +198.7% | +42.5% | +49.8% |  | +90.6% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +61.8% | +167.5% | +30.9% | +61.5% |  | +80.4% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +63.0% | +162.8% | +33.3% | +56.1% |  | +78.8% |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +55.1% | +174.9% | +18.2% | +62.0% |  | +77.5% |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +57.2% | +174.0% | +17.9% | +58.4% |  | +76.9% |
| Db8x4.Q75x50.Dn30 | month-end | drift | storm | +67.5% | +166.1% | +30.7% | +64.3% |  | +82.1% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm | +67.9% | +154.7% | +32.5% | +58.2% |  | +78.3% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm + trend half | +44.8% | +117.3% | +28.0% | +40.5% |  | +57.7% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm + trend out | +24.5% | +84.7% | +23.5% | +24.3% |  | +39.3% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | trend half | +48.9% | +130.2% | +32.5% | +45.2% |  | +64.2% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | none | +77.0% | +184.8% | +41.3% | +68.7% |  | +92.9% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm [executed one close later] | -27.0% | -21.9% | -24.6% | -25.4% | -20.8% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -27.4% | -22.3% | -21.5% | -22.1% | -21.1% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -27.7% | -22.3% | -21.8% | -21.7% | -21.1% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -24.2% | -22.9% | -23.0% | -23.7% | -21.7% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -25.2% | -22.8% | -24.9% | -23.5% | -24.4% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -28.0% | -23.1% | -24.1% | -24.0% | -27.7% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -29.2% | -23.1% | -24.9% | -23.8% | -23.4% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -27.5% | -23.0% | -24.9% | -24.4% | -23.4% |
| G15.Q75.G67 | storm + trend half | -27.4% | -17.8% | -23.1% | -20.5% | -19.5% |
| G15.Q75.G67 | storm + trend out | -28.8% | -12.7% | -23.1% | -17.4% | -17.7% |
| G15.Q75.G67 | trend half | -29.3% | -24.2% | -30.4% | -21.1% | -19.5% |
| G15.Q75.G67 | none | -30.6% | -34.8% | -36.1% | -24.9% | -21.7% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -20.6% | -14.1% | -22.0% | -16.9% | -15.2% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -21.8% | -16.8% | -23.1% | -19.5% | -19.6% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -20.6% | -14.1% | -28.1% | -16.9% | -15.2% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -20.9% | -20.2% | -17.9% | -19.5% | -17.7% |
| G15.Q75.G67 | storm, V-shape 2x all | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm + V 1x all | -26.7% | -22.4% | -22.8% | -23.7% | -21.7% |
| G15.Q75.G67 | storm + V 2x top-quartile | -26.7% | -22.4% | -22.8% | -23.7% | -21.7% |
| G15.Q75.G67 | storm + V 2x all | -26.7% | -22.4% | -22.8% | -23.7% | -21.7% |
| G15.Q75.G67 | storm + V 3x top-quartile | -26.7% | -22.4% | -22.8% | -23.7% | -21.7% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -26.7% | -22.4% | -22.8% | -23.7% | -21.7% |
| G15.Q75.G67 | storm + V stop-sized all | -26.7% | -22.4% | -22.8% | -23.7% | -21.7% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm + V 2x all, index exit | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm, 2x in V windows | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| Db10.U75.Dn30 | storm | -23.6% | -22.8% | -23.3% | -22.3% | -22.6% |
| Db10.U75.Dn30 | storm [executed one close later] | -24.4% | -21.6% | -24.2% | -24.5% | -21.3% |
| Db10.U75.Dn30 | storm + trend half | -26.4% | -18.9% | -23.3% | -19.5% | -20.4% |
| Db10.U75.Dn30 | storm + trend out | -30.0% | -14.9% | -23.3% | -16.7% | -19.3% |
| Db10.U75.Dn30 | trend half | -28.2% | -25.7% | -28.6% | -20.2% | -20.4% |
| Db10.U75.Dn30 | none | -27.2% | -35.7% | -32.5% | -23.8% | -22.6% |
| Ab10.U75.An30 | storm | -24.4% | -23.1% | -22.8% | -22.1% | -22.6% |
| Ab10.U75.An30 | storm [executed one close later] | -25.6% | -21.9% | -24.1% | -23.9% | -21.3% |
| Ab10.U75.An30 | storm + trend half | -27.7% | -19.1% | -22.8% | -19.0% | -20.4% |
| Ab10.U75.An30 | storm + trend out | -31.7% | -15.2% | -22.8% | -16.0% | -19.3% |
| Ab10.U75.An30 | trend half | -28.9% | -26.0% | -28.2% | -19.7% | -20.4% |
| Ab10.U75.An30 | none | -27.0% | -35.9% | -32.1% | -23.4% | -22.6% |
| Db10x5.Q100x50.U75x50.Dn30 | storm | -24.0% | -23.1% | -22.4% | -25.2% | -24.8% |
| Db10x5.Q100x50.U75x50.Dn30 | storm [executed one close later] | -25.1% | -21.7% | -22.9% | -26.9% | -23.3% |
| Db10x5.Q100x50.U75x50.Dn30 | storm + trend half | -25.8% | -19.5% | -22.4% | -22.4% | -22.2% |
| Db10x5.Q100x50.U75x50.Dn30 | storm + trend out | -28.3% | -16.0% | -22.4% | -19.7% | -21.0% |
| Db10x5.Q100x50.U75x50.Dn30 | trend half | -27.6% | -25.7% | -29.9% | -22.9% | -22.2% |
| Db10x5.Q100x50.U75x50.Dn30 | none | -27.6% | -34.8% | -35.7% | -26.1% | -24.8% |
| Db10x5.Q100x50.U75x100.Dn30 | storm | -23.2% | -23.1% | -22.4% | -23.8% | -24.4% |
| Db10x5.Q100x50.U75x100.Dn30 | storm [executed one close later] | -24.2% | -21.7% | -23.1% | -25.5% | -23.0% |
| Db10x5.Q100x50.U75x100.Dn30 | storm + trend half | -26.1% | -19.5% | -22.4% | -20.9% | -21.8% |
| Db10x5.Q100x50.U75x100.Dn30 | storm + trend out | -29.6% | -16.0% | -22.4% | -18.1% | -20.4% |
| Db10x5.Q100x50.U75x100.Dn30 | trend half | -27.8% | -25.7% | -29.8% | -21.5% | -21.8% |
| Db10x5.Q100x50.U75x100.Dn30 | none | -26.9% | -34.8% | -35.6% | -24.9% | -24.4% |
| Db10x3.Q100x33.U75x100.Dn30 | storm | -23.2% | -23.1% | -22.3% | -23.8% | -24.8% |
| Db10x3.Q100x33.U75x100.Dn30 | storm [executed one close later] | -24.2% | -21.7% | -22.5% | -25.6% | -23.3% |
| Db10x3.Q100x33.U75x100.Dn30 | storm + trend half | -26.1% | -19.5% | -22.3% | -20.9% | -22.2% |
| Db10x3.Q100x33.U75x100.Dn30 | storm + trend out | -29.6% | -16.0% | -22.3% | -18.1% | -21.0% |
| Db10x3.Q100x33.U75x100.Dn30 | trend half | -27.8% | -25.7% | -29.5% | -21.5% | -22.2% |
| Db10x3.Q100x33.U75x100.Dn30 | none | -26.9% | -34.8% | -35.1% | -24.9% | -24.8% |
| Db8.Q75.Dn30 | storm | -25.6% | -23.5% | -24.2% | -25.2% | -22.6% |
| Db8.Q75.Dn30 | storm [executed one close later] | -27.3% | -21.9% | -27.8% | -26.4% | -21.2% |
| Db8.Q75.Dn30 | storm + trend half | -27.8% | -18.9% | -24.2% | -21.8% | -20.3% |
| Db8.Q75.Dn30 | storm + trend out | -30.6% | -14.3% | -24.2% | -18.5% | -18.3% |
| Db8.Q75.Dn30 | trend half | -29.0% | -25.3% | -28.0% | -22.3% | -20.3% |
| Db8.Q75.Dn30 | none | -28.2% | -35.6% | -31.1% | -26.1% | -22.6% |
| Db8x4.Q75x50.Dn30 | storm | -25.3% | -23.2% | -25.4% | -25.1% | -25.8% |
| Db8x4.Q75x50.Dn30 | storm [executed one close later] | -27.1% | -21.5% | -27.7% | -26.3% | -24.7% |
| Db8x4.Q75x50.Dn30 | storm + trend half | -27.5% | -18.8% | -25.4% | -22.0% | -23.5% |
| Db8x4.Q75x50.Dn30 | storm + trend out | -30.4% | -14.5% | -25.4% | -19.1% | -21.6% |
| Db8x4.Q75x50.Dn30 | trend half | -28.8% | -25.2% | -28.6% | -22.5% | -23.5% |
| Db8x4.Q75x50.Dn30 | none | -27.9% | -35.3% | -31.3% | -25.9% | -25.8% |
| exposure: storm (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.4% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 42; median capture 27%, median share of time held 43%, median round trips 5, median re-buy price vs the previous exit +25.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 5 | 27% | +6125% | +56% | 11% | -48% | -16% | +67% | +35% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 9 | 39% | +5097% | +216% | 29% | -85% | -23% | +191% | +21% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 12 | 35% | +3999% | +21% | 5% | -59% | -27% | +45% | +18% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 5 | 31% | +2777% | +114% | 23% | -66% | -15% | +120% | +87% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 36% | +2351% | +14% | 4% | -69% | -27% | +37% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 2 | 15% | +2059% | -11% | -4% | -73% | -34% | +34% | +2335% |
| TDG | 2012-08-22 → 2024-11-27 | 12.3 | 3 | 31% | +1898% | +120% | 26% | -63% | -6% | +127% | +326% |
| HEI | 2012-12-12 → 2025-10-31 | 12.9 | 3 | 12% | +1848% | +33% | 10% | -58% | +2% | +23% | +548% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 7% | +1825% | -11% | -4% | -61% | -5% | -0% | +54% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 46% | +1819% | +88% | 21% | -77% | -20% | +71% | +22% |
| NOW | 2014-08-28 → 2025-07-16 | 10.9 | 11 | 55% | +1524% | +193% | 39% | -51% | -14% | +104% | +19% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 33% | +1506% | +90% | 23% | -33% | -7% | +76% | +9% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 49% | +1456% | +179% | 37% | -48% | -23% | +105% | +26% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 54% | +1437% | +1249% | 95% | -64% | -10% | +753% | -0% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| DPLM.L | 2012-02-01 → 2026-11-19 | 14.8 | 13 | 39% | +1252% | -1% | -0% | -48% | -19% | +17% | +15% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 8 | 44% | +1234% | +96% | 26% | -34% | -13% | +97% | +16% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 19% | +1130% | +16% | 6% | -56% | -4% | +14% | +237% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 48% | +986% | +40% | 14% | -51% | -19% | +83% | +20% |
| FIX | 2023-06-15 → 2026-08-07 | 3.1 | 3 | 89% | +953% | +586% | 82% | -46% | -5% | +240% | +24% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 54% | +856% | +84% | 27% | -37% | -21% | +43% | +30% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 3 | 48% | +816% | +72% | 24% | -48% | -28% | +102% | +138% |
| URI | 2012-12-24 → 2023-10-25 | 10.8 | 4 | 17% | +797% | +50% | 19% | -64% | -9% | +55% | +15% |
| RMS.PA | 2012-03-06 → 2025-07-23 | 13.4 | 14 | 43% | +791% | +48% | 18% | -46% | -13% | +43% | +10% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 48; median capture 28%, median share of time held 46%, median round trips 7, median re-buy price vs the previous exit +20.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -50% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 5 | 27% | +6125% | +56% | 11% | -48% | -16% | +67% | +35% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 9 | 39% | +5097% | +225% | 30% | -85% | -23% | +191% | +21% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 14 | 38% | +3999% | +13% | 3% | -59% | -27% | +45% | +17% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| PANW | 2014-02-07 → 2026-11-12 | 12.8 | 12 | 47% | +2844% | +98% | 20% | -48% | -23% | +105% | +25% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 6 | 34% | +2777% | +95% | 20% | -66% | -15% | +120% | +36% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 16 | 41% | +2351% | +29% | 8% | -69% | -27% | +37% | +14% |
| MPWR | 2015-11-03 → 2026-07-22 | 10.7 | 9 | 63% | +2341% | +432% | 52% | -52% | -19% | +122% | +21% |
| TDG | 2012-08-22 → 2025-08-21 | 13.0 | 7 | 49% | +2128% | +143% | 29% | -63% | -13% | +127% | +30% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 2 | 15% | +2059% | -11% | -4% | -73% | -34% | +34% | +2335% |
| HEI | 2012-12-12 → 2026-12-31 | 14.1 | 10 | 46% | +1952% | +294% | 45% | -58% | -14% | +147% | +15% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 7% | +1825% | -11% | -4% | -61% | -5% | -0% | +54% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 46% | +1819% | +88% | 21% | -77% | -20% | +71% | +22% |
| ASML.AS | 2012-02-14 → 2024-07-30 | 12.5 | 7 | 32% | +1577% | +91% | 23% | -56% | -4% | +81% | +36% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 6 | 24% | +1555% | +105% | 25% | -64% | -9% | +55% | +16% |
| NOW | 2014-08-28 → 2025-07-16 | 10.9 | 11 | 55% | +1524% | +193% | 39% | -51% | -14% | +104% | +19% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 5 | 36% | +1506% | +70% | 19% | -33% | -11% | +76% | +13% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 54% | +1437% | +1249% | 95% | -64% | -10% | +753% | -0% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| DPLM.L | 2012-02-01 → 2026-11-19 | 14.8 | 15 | 49% | +1252% | +8% | 3% | -48% | -19% | +17% | +17% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 8 | 44% | +1234% | +96% | 26% | -34% | -13% | +97% | +16% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |
| LRCX | 2014-03-21 → 2022-01-26 | 7.9 | 8 | 43% | +1090% | +43% | 14% | -45% | -17% | +46% | +12% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 48% | +986% | +40% | 14% | -51% | -19% | +83% | +20% |
| UTHR | 2012-07-25 → 2026-07-01 | 13.9 | 6 | 26% | +986% | +168% | 41% | -60% | -8% | +59% | +31% |
| FIX | 2023-06-15 → 2026-08-07 | 3.1 | 3 | 89% | +953% | +586% | 82% | -46% | -5% | +240% | +24% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 55; median capture 43%, median share of time held 63%, median round trips 3, median re-buy price vs the previous exit +38.9% (100% of re-entries above the exit price), median worst stock drawdown in the span -53% vs median worst trade -11%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-02-28 | 10.0 | 3 | 78% | +7825% | +2298% | 73% | -64% | -17% | +773% | +90% |
| AVGO | 2014-10-20 → 2026-12-31 | 12.2 | 2 | 46% | +6530% | +619% | 47% | -48% | +129% | +214% | +822% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 3 | 75% | +5097% | +1310% | 67% | -85% | +45% | +234% | +115% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 64% | +4069% | +1113% | 67% | -52% | -27% | +574% | +100% |
| AXON | 2013-08-20 → 2026-05-29 | 12.8 | 9 | 63% | +4028% | +92% | 18% | -60% | -44% | +42% | +34% |
| NVDA | 2017-05-16 → 2026-12-31 | 9.6 | 3 | 67% | +3894% | +203% | 30% | -66% | -14% | +210% | +266% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 2 | 22% | +2893% | +193% | 32% | -54% | +22% | +140% | +921% |
| NVMI.TA | 2016-05-11 → 2026-10-30 | 10.5 | 3 | 66% | +2671% | +147% | 27% | -52% | -10% | +139% | +236% |
| SMCI | 2014-06-11 → 2025-10-29 | 11.4 | 3 | 41% | +2226% | +389% | 50% | -85% | +10% | +158% | +150% |
| TDG | 2012-08-22 → 2025-11-28 | 13.3 | 3 | 51% | +2225% | +149% | 29% | -63% | -11% | +157% | +208% |
| MELI | 2012-03-23 → 2025-11-28 | 13.7 | 10 | 67% | +2089% | +211% | 37% | -69% | -23% | +233% | +14% |
| HEI | 2012-12-12 → 2026-05-29 | 13.5 | 5 | 24% | +2035% | +43% | 12% | -58% | -1% | +23% | +61% |
| LOTB.BR | 2013-08-20 → 2026-12-31 | 13.4 | 4 | 47% | +1944% | +267% | 43% | -38% | +37% | +41% | +63% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 9 | 59% | +1819% | +230% | 40% | -77% | -15% | +153% | +16% |
| URI | 2012-12-24 → 2025-11-28 | 12.9 | 2 | 43% | +1771% | +187% | 36% | -64% | +34% | +115% | +553% |
| PANW | 2014-02-07 → 2025-11-26 | 11.8 | 7 | 76% | +1591% | +387% | 56% | -48% | -23% | +204% | +26% |
| ODFL | 2013-01-08 → 2023-12-12 | 10.9 | 2 | 35% | +1576% | +122% | 28% | -38% | +23% | +81% | +654% |
| FTAI | 2019-11-05 → 2026-11-30 | 7.1 | 2 | 32% | +1523% | -28% | -12% | -73% | -34% | +9% | +2151% |
| TSLA | 2014-02-13 → 2023-02-28 | 9.0 | 3 | 45% | +1446% | -20% | -8% | -74% | -12% | -4% | +521% |
| NOW | 2014-08-28 → 2025-10-31 | 11.2 | 5 | 75% | +1444% | +568% | 69% | -51% | -27% | +574% | +26% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 3 | 86% | +1437% | +855% | 83% | -64% | -10% | +996% | +30% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 93% | +1331% | +650% | 76% | -48% | -14% | +663% | +39% |
| DPLM.L | 2012-02-01 → 2026-12-31 | 14.9 | 11 | 43% | +1310% | +33% | 11% | -48% | -19% | +46% | +16% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 70% | +1303% | +567% | 72% | -58% | -16% | +173% | +22% |
| MPWR | 2014-12-09 → 2025-02-28 | 10.2 | 4 | 65% | +1250% | +47% | 15% | -46% | -31% | +183% | +93% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 3 | 76% | +1234% | +471% | 67% | -34% | -8% | +365% | +60% |
| 6857.T | 2020-06-25 → 2026-12-31 | 6.5 | 2 | 43% | +1172% | +228% | 47% | -55% | +50% | +118% | +288% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 3 | 87% | +1153% | +681% | 81% | -47% | -2% | +430% | +27% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 23% | +1130% | -25% | -12% | -56% | -26% | +7% | +237% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 63% | +931% | +291% | 58% | -68% | -2% | +68% | +38% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 49; median capture 44%, median share of time held 58%, median round trips 4, median re-buy price vs the previous exit +35.0% (100% of re-entries above the exit price), median worst stock drawdown in the span -53% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-02-28 | 10.0 | 3 | 78% | +7825% | +2298% | 73% | -64% | -17% | +773% | +90% |
| AVGO | 2014-10-20 → 2026-12-31 | 12.2 | 2 | 42% | +6530% | +380% | 37% | -48% | +53% | +214% | +1282% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 4 | 70% | +5097% | +973% | 60% | -85% | +19% | +191% | +31% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 63% | +4069% | +937% | 63% | -52% | -27% | +406% | +25% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 2 | 22% | +2893% | +193% | 32% | -54% | +22% | +140% | +921% |
| NVDA | 2017-12-27 → 2026-12-31 | 9.0 | 3 | 59% | +2664% | +43% | 11% | -66% | -35% | +179% | +349% |
| AXON | 2014-01-14 → 2026-05-29 | 12.4 | 10 | 57% | +2383% | -41% | -16% | -60% | -44% | +42% | +34% |
| SMCI | 2014-06-11 → 2025-10-29 | 11.4 | 3 | 41% | +2226% | +389% | 50% | -85% | +10% | +158% | +150% |
| TDG | 2012-08-22 → 2025-11-28 | 13.3 | 3 | 39% | +2225% | +119% | 25% | -63% | -9% | +157% | +379% |
| MELI | 2012-03-23 → 2025-11-28 | 13.7 | 10 | 67% | +2089% | +211% | 37% | -69% | -23% | +233% | +14% |
| HEI | 2012-12-12 → 2026-05-29 | 13.5 | 5 | 24% | +2035% | +43% | 12% | -58% | -1% | +23% | +61% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 9 | 50% | +1819% | +148% | 31% | -77% | -20% | +153% | +16% |
| PANW | 2014-02-07 → 2025-05-30 | 11.3 | 9 | 58% | +1656% | +281% | 47% | -48% | -23% | +105% | +24% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 5 | 22% | +1555% | +41% | 12% | -64% | -9% | +42% | +48% |
| FTAI | 2019-11-05 → 2026-11-30 | 7.1 | 2 | 32% | +1523% | -28% | -12% | -73% | -34% | +9% | +2151% |
| TSLA | 2014-02-13 → 2023-02-28 | 9.0 | 3 | 45% | +1446% | -20% | -8% | -74% | -12% | -4% | +521% |
| NOW | 2014-08-28 → 2025-10-31 | 11.2 | 5 | 75% | +1444% | +568% | 69% | -51% | -27% | +574% | +26% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 71% | +1437% | +517% | 67% | -64% | -10% | +290% | +55% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 93% | +1331% | +650% | 76% | -48% | -14% | +663% | +39% |
| DPLM.L | 2012-02-01 → 2026-12-31 | 14.9 | 11 | 43% | +1310% | +33% | 11% | -48% | -19% | +46% | +16% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 70% | +1303% | +567% | 72% | -58% | -16% | +173% | +22% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 3 | 76% | +1234% | +471% | 67% | -34% | -8% | +365% | +60% |
| NIBE-B.ST | 2012-09-18 → 2022-01-14 | 9.3 | 3 | 24% | +1159% | +69% | 21% | -40% | -16% | +110% | +173% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 5 | 81% | +1153% | +411% | 64% | -47% | -8% | +140% | +27% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 23% | +1130% | -25% | -12% | -56% | -26% | +7% | +237% |
| ODFL | 2013-09-25 → 2023-05-31 | 9.7 | 2 | 26% | +956% | +40% | 14% | -38% | -1% | +41% | +654% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 63% | +931% | +291% | 58% | -68% | -2% | +68% | +38% |
| DIM.PA | 2015-02-18 → 2022-05-31 | 7.3 | 4 | 52% | +923% | +26% | 10% | -54% | -26% | +76% | +9% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 5 | 51% | +914% | +704% | 90% | -83% | -1% | +157% | +24% |
| FTNT | 2012-04-09 → 2023-11-30 | 11.6 | 9 | 62% | +843% | +185% | 47% | -51% | -14% | +77% | +15% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 44; median capture 29%, median share of time held 47%, median round trips 6, median re-buy price vs the previous exit +26.9% (100% of re-entries above the exit price), median worst stock drawdown in the span -53% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 57% | +9097% | +1129% | 55% | -64% | -11% | +382% | +35% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 3 | 31% | +6125% | +162% | 23% | -48% | -12% | +234% | +853% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 6 | 56% | +5097% | +2820% | 85% | -85% | -23% | +680% | +18% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 12 | 42% | +3999% | +63% | 13% | -59% | -27% | +45% | +18% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 47% | +3634% | +31% | 7% | -66% | -27% | +125% | +134% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 40% | +2351% | +39% | 10% | -69% | -27% | +74% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 22% | +2059% | -36% | -14% | -73% | -34% | +34% | +1100% |
| TDG | 2012-08-22 → 2024-11-27 | 12.3 | 3 | 31% | +1898% | +120% | 26% | -63% | -6% | +127% | +326% |
| HEI | 2012-12-12 → 2025-10-31 | 12.9 | 3 | 12% | +1848% | +33% | 10% | -58% | +2% | +23% | +548% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 46% | +1819% | +88% | 21% | -77% | -20% | +71% | +22% |
| TSLA | 2014-02-13 → 2022-10-31 | 8.7 | 3 | 33% | +1610% | +4% | 1% | -61% | -5% | +13% | +507% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 5 | 20% | +1555% | +69% | 19% | -64% | -9% | +71% | +48% |
| NOW | 2014-08-28 → 2025-07-16 | 10.9 | 11 | 56% | +1524% | +206% | 40% | -51% | -14% | +119% | +19% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 57% | +1456% | +238% | 44% | -48% | -23% | +105% | +24% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 64% | +1437% | +711% | 77% | -64% | -10% | +412% | +23% |
| XYZ | 2016-12-13 → 2021-11-30 | 5.0 | 3 | 69% | +1381% | +94% | 25% | -62% | -45% | +340% | +255% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 84% | +1331% | +340% | 56% | -48% | -14% | +328% | +50% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 50% | +1303% | +359% | 58% | -58% | -16% | +112% | +27% |
| DPLM.L | 2012-02-01 → 2026-11-19 | 14.8 | 13 | 40% | +1252% | -5% | -2% | -48% | -19% | +17% | +16% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 7 | 47% | +1234% | +122% | 31% | -34% | -13% | +139% | +18% |
| DIM.PA | 2015-02-18 → 2022-01-31 | 7.0 | 4 | 36% | +1173% | +46% | 15% | -37% | -8% | +76% | +9% |
| SMCI | 2014-06-11 → 2025-01-31 | 10.6 | 3 | 28% | +1159% | +215% | 45% | -85% | -6% | +158% | +121% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 59% | +1153% | +329% | 58% | -47% | -10% | +85% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 19% | +1130% | +16% | 6% | -56% | -4% | +14% | +237% |
| FTNT | 2012-04-09 → 2023-08-31 | 11.4 | 11 | 58% | +980% | +108% | 31% | -51% | -19% | +103% | +20% |
| ODFL | 2013-09-25 → 2023-05-09 | 9.6 | 2 | 19% | +962% | +58% | 19% | -38% | -0% | +59% | +571% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 36% | +914% | +312% | 61% | -83% | -1% | +91% | +36% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 66% | +856% | +73% | 24% | -37% | -21% | +45% | +31% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 45; median capture 31%, median share of time held 47%, median round trips 5, median re-buy price vs the previous exit +27.2% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 56% | +9097% | +1146% | 56% | -64% | -11% | +389% | +35% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 3 | 31% | +6125% | +162% | 23% | -48% | -12% | +234% | +853% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 6 | 56% | +5097% | +2820% | 85% | -85% | -23% | +680% | +18% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 12 | 41% | +3999% | +14% | 4% | -59% | -27% | +45% | +18% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 45% | +3634% | +69% | 15% | -66% | -16% | +125% | +99% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 24% | +3042% | +687% | 60% | -72% | +31% | +158% | +121% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 40% | +2351% | +39% | 10% | -69% | -27% | +74% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| TDG | 2012-08-22 → 2024-11-27 | 12.3 | 3 | 31% | +1898% | +120% | 26% | -63% | -6% | +127% | +326% |
| HEI | 2012-12-12 → 2025-10-31 | 12.9 | 3 | 12% | +1848% | +33% | 10% | -58% | +2% | +23% | +548% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 46% | +1819% | +88% | 21% | -77% | -20% | +71% | +22% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 29% | +1738% | +12% | 4% | -61% | -5% | +13% | +507% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 5 | 20% | +1555% | +69% | 19% | -64% | -9% | +71% | +48% |
| NOW | 2014-08-28 → 2025-07-16 | 10.9 | 11 | 56% | +1524% | +206% | 40% | -51% | -14% | +119% | +19% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 57% | +1456% | +238% | 44% | -48% | -23% | +105% | +24% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 59% | +1437% | +715% | 77% | -64% | -10% | +415% | +22% |
| XYZ | 2016-12-13 → 2021-11-30 | 5.0 | 4 | 63% | +1381% | +52% | 16% | -62% | -45% | +317% | +32% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 84% | +1331% | +351% | 57% | -48% | -14% | +339% | +50% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 50% | +1303% | +359% | 58% | -58% | -16% | +112% | +27% |
| DPLM.L | 2012-02-01 → 2026-11-19 | 14.8 | 13 | 40% | +1252% | -5% | -2% | -48% | -19% | +17% | +16% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 7 | 47% | +1234% | +122% | 31% | -34% | -13% | +139% | +18% |
| DIM.PA | 2015-02-18 → 2022-01-31 | 7.0 | 4 | 36% | +1173% | +46% | 15% | -37% | -8% | +76% | +9% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 59% | +1153% | +329% | 58% | -47% | -10% | +85% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 19% | +1130% | +16% | 6% | -56% | -4% | +14% | +237% |
| FTNT | 2012-04-09 → 2023-08-31 | 11.4 | 11 | 58% | +980% | +108% | 31% | -51% | -19% | +103% | +20% |
| ODFL | 2013-09-25 → 2023-05-09 | 9.6 | 2 | 19% | +962% | +58% | 19% | -38% | -0% | +59% | +571% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 36% | +914% | +312% | 61% | -83% | -1% | +91% | +36% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 66% | +856% | +73% | 24% | -37% | -21% | +45% | +31% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 46; median capture 31%, median share of time held 47%, median round trips 5, median re-buy price vs the previous exit +29.3% (100% of re-entries above the exit price), median worst stock drawdown in the span -53% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 56% | +9097% | +1146% | 56% | -64% | -11% | +389% | +35% |
| AXON | 2013-08-20 → 2025-09-08 | 12.1 | 13 | 42% | +6713% | +93% | 16% | -59% | -18% | +45% | +17% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 3 | 31% | +6125% | +162% | 23% | -48% | -12% | +234% | +853% |
| NVDA | 2017-05-16 → 2026-11-05 | 9.5 | 5 | 50% | +5296% | +248% | 31% | -66% | -15% | +151% | +86% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 6 | 59% | +5097% | +3099% | 88% | -85% | -23% | +884% | +18% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 7 | 50% | +4069% | +360% | 41% | -52% | -27% | +172% | +42% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 22% | +3042% | +665% | 59% | -72% | +27% | +158% | +125% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 40% | +2351% | +47% | 12% | -69% | -27% | +75% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| TDG | 2012-08-22 → 2024-11-27 | 12.3 | 3 | 31% | +1898% | +120% | 26% | -63% | -6% | +127% | +326% |
| HEI | 2012-12-12 → 2025-10-31 | 12.9 | 3 | 12% | +1848% | +33% | 10% | -58% | +2% | +23% | +548% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 11 | 49% | +1819% | +74% | 19% | -77% | -20% | +71% | +23% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 29% | +1738% | +12% | 4% | -61% | -5% | +13% | +507% |
| XYZ | 2016-12-13 → 2021-10-05 | 4.8 | 4 | 55% | +1577% | +62% | 17% | -62% | -45% | +317% | +32% |
| NOW | 2014-08-28 → 2025-07-16 | 10.9 | 11 | 55% | +1524% | +193% | 39% | -51% | -14% | +104% | +19% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 34% | +1506% | +84% | 22% | -33% | -7% | +76% | +9% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 54% | +1456% | +124% | 29% | -48% | -23% | +54% | +28% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 59% | +1437% | +715% | 77% | -64% | -10% | +415% | +22% |
| URI | 2012-12-24 → 2024-06-28 | 11.5 | 3 | 23% | +1365% | +132% | 31% | -64% | -9% | +101% | +210% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 84% | +1331% | +351% | 57% | -48% | -14% | +339% | +50% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 9 | 48% | +1303% | +245% | 47% | -58% | -16% | +108% | +28% |
| DPLM.L | 2012-02-01 → 2026-11-19 | 14.8 | 13 | 39% | +1252% | -1% | -0% | -48% | -19% | +17% | +15% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 7 | 47% | +1234% | +122% | 31% | -34% | -13% | +139% | +18% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 19% | +1130% | +16% | 6% | -56% | -4% | +14% | +237% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 49% | +986% | +47% | 16% | -51% | -19% | +83% | +20% |
| ODFL | 2013-09-25 → 2023-05-09 | 9.6 | 2 | 19% | +962% | +49% | 17% | -38% | -6% | +59% | +613% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 36% | +914% | +312% | 61% | -83% | -1% | +91% | +36% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 60% | +856% | +93% | 29% | -37% | -21% | +50% | +30% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 25, 2013: 41, 2014: 38, 2015: 55, 2016: 50, 2017: 57, 2018: 61, 2019: 59, 2020: 52, 2021: 74, 2022: 78, 2023: 41, 2024: 56, 2025: 66, 2026: 64. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AXON | 2013-07-31 | 2026-04-30 | 85 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| TDG | 2012-11-30 | 2025-10-31 | 83 | 2012, 2013, 2014, 2015, 2016, 2017, 2019, 2020, 2024, 2025 |
| MPWR | 2014-11-28 | 2025-01-31 | 83 | 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| ANET | 2017-07-31 | 2026-12-31 | 80 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| NVDA | 2017-04-28 | 2026-11-30 | 80 | 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026 |
| SHOP.TO | 2017-12-29 | 2026-10-30 | 76 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| 2382.HK | 2014-04-30 | 2022-01-31 | 74 | 2014, 2015, 2016, 2017, 2018, 2019, 2021, 2022 |
| URI | 2013-01-31 | 2025-10-31 | 72 | 2013, 2014, 2015, 2018, 2022, 2023, 2024, 2025 |
| MELI | 2017-07-31 | 2025-10-31 | 72 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| DXCM | 2014-02-28 | 2022-03-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| NFLX | 2014-04-30 | 2020-01-31 | 70 | 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| LOTB.BR | 2013-06-28 | 2025-02-28 | 68 | 2013, 2015, 2016, 2017, 2021, 2022, 2023, 2024, 2025 |
| AVGO | 2014-11-28 | 2026-12-31 | 67 | 2014, 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| AMZN | 2013-02-28 | 2021-05-31 | 67 | 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| ADBE | 2016-08-31 | 2021-12-31 | 65 | 2016, 2017, 2018, 2019, 2020, 2021 |
| GMAB.CO | 2014-01-31 | 2022-02-28 | 63 | 2014, 2015, 2016, 2017, 2018, 2021, 2022 |
| CPRT | 2017-05-31 | 2024-11-29 | 62 | 2017, 2018, 2019, 2020, 2021, 2023, 2024 |
| PANW | 2015-06-30 | 2025-08-29 | 62 | 2015, 2016, 2019, 2020, 2022, 2023, 2024, 2025 |
| 0700.HK | 2014-01-31 | 2019-01-31 | 61 | 2014, 2015, 2016, 2017, 2018, 2019 |
| NOW | 2015-04-30 | 2025-09-30 | 61 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| VEEV | 2017-02-28 | 2022-01-31 | 60 | 2017, 2018, 2019, 2020, 2021, 2022 |
| FTNT | 2012-11-30 | 2023-10-31 | 59 | 2012, 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2023 |
| EVO.ST | 2017-10-31 | 2022-08-31 | 59 | 2017, 2018, 2019, 2020, 2021, 2022 |
| META | 2015-01-30 | 2026-03-31 | 57 | 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| NVMI.TA | 2017-12-29 | 2026-09-30 | 56 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| TSLA | 2013-11-29 | 2023-01-31 | 53 | 2013, 2014, 2015, 2016, 2020, 2021, 2022, 2023 |
| REGN | 2012-11-30 | 2024-03-29 | 52 | 2012, 2013, 2014, 2015, 2016, 2023, 2024 |
| ERF.PA | 2012-11-30 | 2022-05-31 | 51 | 2012, 2013, 2014, 2017, 2018, 2021, 2022 |
| NEM.DE | 2015-10-30 | 2020-10-30 | 49 | 2015, 2016, 2017, 2018, 2019, 2020 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| KLAC | 2012-11-30 | 2023-09-29 | 46 | 2012, 2017, 2018, 2020, 2021, 2022, 2023 |
| NTRA | 2021-01-29 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| ISRG | 2012-11-30 | 2025-08-29 | 44 | 2012, 2013, 2017, 2018, 2019, 2020, 2024, 2025 |
| SAF.PA | 2014-04-30 | 2026-04-30 | 44 | 2014, 2018, 2019, 2020, 2024, 2025, 2026 |
| TEAM | 2018-08-31 | 2022-02-28 | 43 | 2018, 2019, 2020, 2021, 2022 |
| ODFL | 2012-11-30 | 2023-10-31 | 42 | 2012, 2013, 2014, 2015, 2022, 2023 |
| LIFCO-B.ST | 2017-06-30 | 2022-08-31 | 42 | 2017, 2019, 2020, 2021, 2022 |
| MC.PA | 2018-03-30 | 2023-08-31 | 42 | 2018, 2019, 2020, 2021, 2022, 2023 |
| FTAI | 2018-06-29 | 2026-10-30 | 42 | 2018, 2023, 2024, 2025, 2026 |
| APO | 2014-01-31 | 2025-10-31 | 41 | 2014, 2020, 2021, 2023, 2024, 2025 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 15, 2013: 26, 2014: 30, 2015: 49, 2016: 42, 2017: 39, 2018: 41, 2019: 42, 2020: 41, 2021: 53, 2022: 48, 2023: 19, 2024: 31, 2025: 46, 2026: 45. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| 2382.HK | 2014-04-30 | 2022-01-31 | 74 | 2014, 2015, 2016, 2017, 2018, 2019, 2021, 2022 |
| MELI | 2017-07-31 | 2025-10-31 | 72 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| DXCM | 2014-02-28 | 2022-03-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| NFLX | 2014-04-30 | 2020-01-31 | 70 | 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| AXON | 2014-11-28 | 2026-04-30 | 69 | 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| AMZN | 2013-02-28 | 2021-05-31 | 67 | 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| SHOP.TO | 2018-10-31 | 2026-10-30 | 66 | 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| NVDA | 2017-07-31 | 2026-11-30 | 65 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| ANET | 2017-07-31 | 2026-12-31 | 64 | 2017, 2018, 2019, 2024, 2025, 2026 |
| LOTB.BR | 2015-12-31 | 2025-02-28 | 64 | 2015, 2016, 2017, 2021, 2022, 2023, 2024, 2025 |
| TDG | 2012-11-30 | 2025-10-31 | 60 | 2012, 2013, 2014, 2015, 2016, 2017, 2025 |
| NOW | 2015-07-31 | 2025-09-30 | 58 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| VEEV | 2017-05-31 | 2022-01-31 | 57 | 2017, 2018, 2019, 2020, 2021, 2022 |
| AVGO | 2015-04-30 | 2026-12-31 | 56 | 2015, 2016, 2017, 2018, 2025, 2026 |
| MPWR | 2015-06-30 | 2022-11-30 | 53 | 2015, 2016, 2017, 2018, 2021, 2022 |
| TSLA | 2013-11-29 | 2023-01-31 | 53 | 2013, 2014, 2015, 2016, 2020, 2021, 2022, 2023 |
| ERF.PA | 2012-11-30 | 2022-05-31 | 51 | 2012, 2013, 2014, 2017, 2018, 2021, 2022 |
| EVO.ST | 2018-07-31 | 2022-08-31 | 50 | 2018, 2019, 2020, 2021, 2022 |
| FTNT | 2015-11-30 | 2023-10-31 | 50 | 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| 0700.HK | 2015-04-30 | 2019-01-31 | 46 | 2015, 2016, 2017, 2018, 2019 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| NTRA | 2021-01-29 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| ADBE | 2018-01-31 | 2021-08-31 | 44 | 2018, 2019, 2020, 2021 |
| FTAI | 2018-06-29 | 2026-10-30 | 41 | 2018, 2024, 2025, 2026 |
| REGN | 2012-12-31 | 2016-03-31 | 40 | 2012, 2013, 2014, 2015, 2016 |
| INCY | 2014-04-30 | 2026-12-31 | 40 | 2014, 2015, 2016, 2017, 2026 |
| XYZ | 2018-10-31 | 2022-05-31 | 39 | 2018, 2019, 2020, 2021, 2022 |
| TEAM | 2018-12-31 | 2022-02-28 | 39 | 2018, 2019, 2020, 2021, 2022 |
| TWLO | 2019-04-30 | 2022-04-29 | 37 | 2019, 2020, 2021, 2022 |
| PANW | 2015-11-30 | 2025-04-30 | 37 | 2015, 2016, 2019, 2020, 2022, 2023, 2024, 2025 |
| SMCI | 2015-02-27 | 2025-08-29 | 36 | 2015, 2016, 2024, 2025 |
| HTHT | 2016-11-30 | 2019-09-30 | 35 | 2016, 2017, 2018, 2019 |
| CNC | 2012-11-30 | 2016-12-30 | 34 | 2012, 2013, 2015, 2016 |
| PGHN.SW | 2016-05-31 | 2022-01-31 | 34 | 2016, 2017, 2018, 2021, 2022 |
| PWR | 2024-04-30 | 2026-12-31 | 33 | 2024, 2025, 2026 |
| MC.PA | 2018-03-30 | 2023-08-31 | 32 | 2018, 2019, 2020, 2023 |
| ULTA | 2012-11-30 | 2017-09-29 | 31 | 2012, 2013, 2016, 2017 |
| META | 2015-09-30 | 2018-02-28 | 30 | 2015, 2016, 2017, 2018 |
| GMAB.CO | 2015-04-30 | 2021-10-29 | 30 | 2015, 2016, 2017, 2018, 2021 |
| DSV.CO | 2017-04-28 | 2022-06-30 | 30 | 2017, 2018, 2021, 2022 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 10, 2013: 24, 2014: 20, 2015: 22, 2016: 20, 2017: 22, 2018: 19, 2019: 15, 2020: 17, 2021: 15, 2022: 21, 2023: 18, 2024: 20, 2025: 21, 2026: 17. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| 2382.HK | 2014-04-30 | 2018-11-30 | 45 | 2014, 2015, 2016, 2017, 2018 |
| DXCM | 2014-02-28 | 2020-09-30 | 42 | 2014, 2015, 2016, 2019, 2020 |
| NVDA | 2017-07-31 | 2025-09-30 | 41 | 2017, 2018, 2021, 2022, 2024, 2025 |
| TSLA | 2013-11-29 | 2022-09-30 | 39 | 2013, 2014, 2015, 2020, 2021, 2022 |
| SHOP.TO | 2018-10-31 | 2021-11-30 | 38 | 2018, 2019, 2020, 2021 |
| FIX | 2023-03-31 | 2026-11-30 | 36 | 2023, 2024, 2025, 2026 |
| NFLX | 2014-04-30 | 2019-04-30 | 34 | 2014, 2015, 2016, 2017, 2018, 2019 |
| HTHT | 2016-11-30 | 2019-03-29 | 29 | 2016, 2017, 2018, 2019 |
| VEEV | 2017-05-31 | 2020-07-31 | 29 | 2017, 2018, 2019, 2020 |
| EVO.ST | 2018-07-31 | 2022-02-28 | 27 | 2018, 2020, 2021, 2022 |
| AXON | 2014-12-31 | 2025-06-30 | 27 | 2014, 2015, 2019, 2020, 2024, 2025 |
| ANET | 2017-08-31 | 2024-12-31 | 27 | 2017, 2018, 2024 |
| PLTR | 2024-10-31 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| LOTB.BR | 2016-01-29 | 2024-03-29 | 24 | 2016, 2017, 2022, 2023, 2024 |
| FTNT | 2019-11-29 | 2023-07-31 | 24 | 2019, 2020, 2021, 2022, 2023 |
| FTAI | 2024-01-31 | 2026-02-27 | 23 | 2024, 2025, 2026 |
| MELI | 2017-07-31 | 2021-02-26 | 21 | 2017, 2018, 2019, 2020, 2021 |
| AVGO | 2015-04-30 | 2017-10-31 | 21 | 2015, 2016, 2017 |
| TWLO | 2019-04-30 | 2020-11-30 | 20 | 2019, 2020 |
| SMCI | 2015-02-27 | 2025-03-31 | 20 | 2015, 2016, 2024, 2025 |
| REGN | 2012-12-31 | 2015-01-30 | 19 | 2012, 2013, 2014, 2015 |
| ULTA | 2012-11-30 | 2017-05-31 | 18 | 2012, 2013, 2016, 2017 |
| CRDO | 2025-05-30 | 2026-10-30 | 18 | 2025, 2026 |
| TEAM | 2018-12-31 | 2020-05-29 | 18 | 2018, 2019, 2020 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| XYZ | 2018-10-31 | 2021-10-29 | 17 | 2018, 2019, 2021 |
| ERF.PA | 2012-11-30 | 2014-03-31 | 17 | 2012, 2013, 2014 |
| PANW | 2015-11-30 | 2023-01-31 | 16 | 2015, 2016, 2022, 2023 |
| ASM.AS | 2020-03-31 | 2023-01-31 | 16 | 2020, 2021, 2022, 2023 |
| INSM | 2025-01-31 | 2026-04-30 | 16 | 2025, 2026 |
| INCY | 2014-08-29 | 2015-11-30 | 16 | 2014, 2015 |
| RMS.PA | 2013-03-29 | 2024-05-31 | 16 | 2013, 2023, 2024 |
| NEM.DE | 2016-02-29 | 2017-10-31 | 16 | 2016, 2017 |
| APO | 2014-01-31 | 2024-05-31 | 15 | 2014, 2023, 2024 |
| AMZN | 2016-04-29 | 2018-08-31 | 15 | 2016, 2017, 2018 |
| GMAB.CO | 2015-05-29 | 2017-09-29 | 15 | 2015, 2016, 2017 |
| TFII.TO | 2013-01-31 | 2023-03-31 | 15 | 2013, 2022, 2023 |
| URI | 2013-09-30 | 2024-07-31 | 15 | 2013, 2014, 2024 |
| ILMN | 2014-04-30 | 2015-08-31 | 14 | 2014, 2015 |
| SE | 2020-12-31 | 2022-01-31 | 14 | 2020, 2021, 2022 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 10, 2013: 24, 2014: 20, 2015: 22, 2016: 20, 2017: 22, 2018: 19, 2019: 15, 2020: 17, 2021: 15, 2022: 21, 2023: 18, 2024: 20, 2025: 21, 2026: 17. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| 2382.HK | 2014-04-30 | 2018-11-30 | 45 | 2014, 2015, 2016, 2017, 2018 |
| DXCM | 2014-02-28 | 2020-09-30 | 42 | 2014, 2015, 2016, 2019, 2020 |
| NVDA | 2017-07-31 | 2025-09-30 | 41 | 2017, 2018, 2021, 2022, 2024, 2025 |
| TSLA | 2013-11-29 | 2022-09-30 | 39 | 2013, 2014, 2015, 2020, 2021, 2022 |
| SHOP.TO | 2018-10-31 | 2021-11-30 | 38 | 2018, 2019, 2020, 2021 |
| FIX | 2023-03-31 | 2026-11-30 | 36 | 2023, 2024, 2025, 2026 |
| NFLX | 2014-04-30 | 2019-04-30 | 34 | 2014, 2015, 2016, 2017, 2018, 2019 |
| HTHT | 2016-11-30 | 2019-03-29 | 29 | 2016, 2017, 2018, 2019 |
| VEEV | 2017-05-31 | 2020-07-31 | 29 | 2017, 2018, 2019, 2020 |
| EVO.ST | 2018-07-31 | 2022-02-28 | 27 | 2018, 2020, 2021, 2022 |
| AXON | 2014-12-31 | 2025-06-30 | 27 | 2014, 2015, 2019, 2020, 2024, 2025 |
| ANET | 2017-08-31 | 2024-12-31 | 27 | 2017, 2018, 2024 |
| PLTR | 2024-10-31 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| LOTB.BR | 2016-01-29 | 2024-03-29 | 24 | 2016, 2017, 2022, 2023, 2024 |
| FTNT | 2019-11-29 | 2023-07-31 | 24 | 2019, 2020, 2021, 2022, 2023 |
| FTAI | 2024-01-31 | 2026-02-27 | 23 | 2024, 2025, 2026 |
| MELI | 2017-07-31 | 2021-02-26 | 21 | 2017, 2018, 2019, 2020, 2021 |
| AVGO | 2015-04-30 | 2017-10-31 | 21 | 2015, 2016, 2017 |
| TWLO | 2019-04-30 | 2020-11-30 | 20 | 2019, 2020 |
| SMCI | 2015-02-27 | 2025-03-31 | 20 | 2015, 2016, 2024, 2025 |
| REGN | 2012-12-31 | 2015-01-30 | 19 | 2012, 2013, 2014, 2015 |
| ULTA | 2012-11-30 | 2017-05-31 | 18 | 2012, 2013, 2016, 2017 |
| CRDO | 2025-05-30 | 2026-10-30 | 18 | 2025, 2026 |
| TEAM | 2018-12-31 | 2020-05-29 | 18 | 2018, 2019, 2020 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| XYZ | 2018-10-31 | 2021-10-29 | 17 | 2018, 2019, 2021 |
| ERF.PA | 2012-11-30 | 2014-03-31 | 17 | 2012, 2013, 2014 |
| PANW | 2015-11-30 | 2023-01-31 | 16 | 2015, 2016, 2022, 2023 |
| ASM.AS | 2020-03-31 | 2023-01-31 | 16 | 2020, 2021, 2022, 2023 |
| INSM | 2025-01-31 | 2026-04-30 | 16 | 2025, 2026 |
| INCY | 2014-08-29 | 2015-11-30 | 16 | 2014, 2015 |
| RMS.PA | 2013-03-29 | 2024-05-31 | 16 | 2013, 2023, 2024 |
| NEM.DE | 2016-02-29 | 2017-10-31 | 16 | 2016, 2017 |
| APO | 2014-01-31 | 2024-05-31 | 15 | 2014, 2023, 2024 |
| AMZN | 2016-04-29 | 2018-08-31 | 15 | 2016, 2017, 2018 |
| GMAB.CO | 2015-05-29 | 2017-09-29 | 15 | 2015, 2016, 2017 |
| TFII.TO | 2013-01-31 | 2023-03-31 | 15 | 2013, 2022, 2023 |
| URI | 2013-09-30 | 2024-07-31 | 15 | 2013, 2014, 2024 |
| ILMN | 2014-04-30 | 2015-08-31 | 14 | 2014, 2015 |
| SE | 2020-12-31 | 2022-01-31 | 14 | 2020, 2021, 2022 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 9, 2013: 21, 2014: 19, 2015: 19, 2016: 21, 2017: 26, 2018: 19, 2019: 17, 2020: 17, 2021: 19, 2022: 30, 2023: 26, 2024: 21, 2025: 16, 2026: 17. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NVDA | 2017-04-28 | 2025-03-31 | 49 | 2017, 2018, 2021, 2022, 2023, 2024, 2025 |
| SHOP.TO | 2017-12-29 | 2021-11-30 | 47 | 2017, 2018, 2019, 2020, 2021 |
| DXCM | 2014-02-28 | 2020-09-30 | 40 | 2014, 2015, 2016, 2019, 2020 |
| TSLA | 2013-11-29 | 2022-09-30 | 39 | 2013, 2014, 2015, 2020, 2021, 2022 |
| ANET | 2017-08-31 | 2024-07-31 | 39 | 2017, 2018, 2022, 2023, 2024 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 38 | 2014, 2015, 2016, 2017, 2018 |
| GMAB.CO | 2014-01-31 | 2017-09-29 | 38 | 2014, 2015, 2016, 2017 |
| FIX | 2023-03-31 | 2026-11-30 | 32 | 2023, 2024, 2025, 2026 |
| NFLX | 2014-04-30 | 2019-04-30 | 29 | 2014, 2015, 2016, 2017, 2018, 2019 |
| HTHT | 2016-11-30 | 2019-03-29 | 27 | 2016, 2017, 2018, 2019 |
| EVO.ST | 2017-10-31 | 2022-01-31 | 27 | 2017, 2018, 2020, 2021, 2022 |
| PANW | 2015-06-30 | 2023-11-30 | 27 | 2015, 2016, 2022, 2023 |
| AVGO | 2014-11-28 | 2017-01-31 | 24 | 2014, 2015, 2016, 2017 |
| PLTR | 2024-10-31 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| AXON | 2013-07-31 | 2020-01-31 | 24 | 2013, 2014, 2015, 2019, 2020 |
| PNDORA.CO | 2014-03-31 | 2016-06-30 | 23 | 2014, 2015, 2016 |
| FTAI | 2023-12-29 | 2026-02-27 | 23 | 2023, 2024, 2025, 2026 |
| APP | 2024-11-29 | 2026-07-31 | 21 | 2024, 2025, 2026 |
| TEAM | 2018-08-31 | 2020-05-29 | 21 | 2018, 2019, 2020 |
| TWLO | 2019-04-30 | 2020-11-30 | 20 | 2019, 2020 |
| GILD | 2013-02-28 | 2014-10-31 | 20 | 2013, 2014 |
| CRDO | 2025-02-28 | 2026-10-30 | 19 | 2025, 2026 |
| FTNT | 2018-11-30 | 2023-03-31 | 18 | 2018, 2019, 2022, 2023 |
| NEM.DE | 2015-10-30 | 2017-05-31 | 18 | 2015, 2016, 2017 |
| URI | 2013-03-29 | 2024-05-31 | 18 | 2013, 2014, 2023, 2024 |
| MELI | 2017-07-31 | 2021-01-29 | 17 | 2017, 2018, 2019, 2020, 2021 |
| ULTA | 2012-11-30 | 2023-04-28 | 17 | 2012, 2013, 2016, 2017, 2022, 2023 |
| VEEV | 2017-05-31 | 2020-06-30 | 17 | 2017, 2018, 2019, 2020 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| ERF.PA | 2012-11-30 | 2014-02-28 | 16 | 2012, 2013, 2014 |
| REGN | 2012-11-30 | 2023-09-29 | 16 | 2012, 2013, 2014, 2023 |
| VRT | 2024-04-30 | 2025-06-30 | 15 | 2024, 2025 |
| SE | 2020-12-31 | 2025-08-29 | 15 | 2020, 2021, 2022, 2025 |
| INSM | 2025-02-28 | 2026-04-30 | 14 | 2025, 2026 |
| AMZN | 2016-04-29 | 2017-05-31 | 14 | 2016, 2017 |
| NOVO-B.CO | 2023-04-28 | 2024-04-30 | 13 | 2023, 2024 |
| INCY | 2014-09-30 | 2015-09-30 | 13 | 2014, 2015 |
| CVNA | 2020-08-31 | 2022-02-28 | 13 | 2020, 2021, 2022 |
| OKTA | 2019-11-29 | 2020-11-30 | 13 | 2019, 2020 |
| 6857.T | 2020-01-31 | 2026-12-31 | 13 | 2020, 2021, 2025, 2026 |

**Stock-level V-shape channel** (the storm rule's credit gate — HY OAS +1.5 points since the index peak, then 5% under its 1-month high — with each stock's own confirmation, stop and exit; a fall of 25%+ from the stock's own peak; one trade per stock per episode). Leverage variants: 1x all; 2x on the list's quality top quartile; 2x all; 3x top quartile; 3x top quartile + 2x rest; stop-sized (3x if the stop is within 5%, else 2x).

Episodes for G15.Q75.G67 (names on the list at entry; returns unlevered, per trade):

| Episode (index peak) | Trades | via third / double bottom | Median fall | Median stop gap | Win rate | Avg return | Median return | Stopped | Exit at peak | Kept on at 1x after | Top-quartile names | Median days |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018-08-29 | 24 | 15 / 9 | 39% | 5.6% | 58% | +15.6% | +16.4% | 10 | 12 | 8 | 4 | 68 |
| 2020-02-19 | 41 | 33 / 8 | 38% | 6.2% | 61% | +20.5% | +22.4% | 16 | 24 | 15 | 10 | 22 |
| 2025-02-19 | 38 | 26 / 12 | 40% | 5.3% | 53% | +21.1% | +19.6% | 18 | 19 | 14 | 10 | 44 |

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
| 2018-08-29 | EVO.ST | 16.16 (2018-07-24) | 10.95 (2018-12-27) | 32% | db | 2019-01-09, 12.37 | 9.0% | 2019-04-11, 16.29 | peak | +31.7% |  | 1x |
| 2018-08-29 | MONC.MI | 44.14 (2018-06-14) | 27.08 (2018-12-17) | 39% | db | 2019-01-09, 31.84 | 12.4% | 2020-01-09, 40.98 | time | +28.7% |  | 1x |
| 2018-08-29 | 0700.HK | 53.12 (2018-01-23) | 28.20 (2018-10-30) | 47% | third | 2019-01-10, 36.82 | 0.8% | 2019-01-14, 36.00 | stop | -2.2% |  | 1x |
| 2018-08-29 | STMN.SW | 76.99 (2018-08-14) | 56.56 (2019-01-03) | 27% | third | 2019-01-14, 64.05 | 1.1% | 2019-03-15, 77.33 | peak | +20.7% |  | 1x |
| 2018-08-29 | SCHW | 52.95 (2018-05-22) | 34.17 (2018-12-24) | 35% | third | 2019-01-17, 41.91 | 3.5% | 2019-02-07, 40.36 | stop | -3.7% |  | 1x |
| 2018-08-29 | P | 26.56 (2018-08-24) | 14.80 (2018-12-24) | 44% | db | 2019-01-18, 17.77 | 13.2% | 2019-06-27, 15.35 | stop | -13.6% |  | 1x |
| 2018-08-29 | LITE | 73.20 (2018-03-14) | 37.50 (2018-11-12) | 49% | db | 2019-01-18, 47.03 | 20.2% | 2019-11-27, 73.91 | peak | +57.2% |  | 1x |
| 2018-08-29 | CVNA | 12.61 (2018-08-29) | 5.97 (2018-12-21) | 53% | db | 2019-01-24, 7.68 | 21.4% | 2019-04-11, 12.71 | peak | +65.5% |  | 1x |
| 2018-08-29 | 000660.KS | 78.79 (2018-05-23) | 46.13 (2018-12-20) | 41% | db | 2019-01-24, 57.06 | 17.9% | 2020-01-13, 79.97 | peak | +40.1% | yes | 2x |
| 2018-08-29 | RMS.PA | 660.65 (2018-05-22) | 492.58 (2019-01-03) | 25% | third | 2019-01-31, 565.04 | 2.9% | 2019-06-11, 661.20 | peak | +17.0% | yes | 2x |
| 2018-08-29 | META | 215.27 (2018-07-25) | 122.79 (2018-12-24) | 43% | third | 2019-02-01, 164.01 | 6.3% | 2020-01-09, 216.06 | peak | +31.7% |  | 1x |
| 2018-08-29 | BIM.PA | 90.95 (2018-06-14) | 56.52 (2019-01-03) | 38% | third | 2019-02-06, 68.25 | 0.4% | 2019-02-07, 67.99 | stop | -0.4% |  | 1x |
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
| 2020-02-19 | MONC.MI | 42.67 (2020-01-16) | 26.25 (2020-03-12) | 38% | db | 2020-03-25, 33.02 | 19.6% | 2020-11-11, 42.90 | peak | +29.9% |  | 1x |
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
| 2020-02-19 | GMAB.CO | 242.38 (2020-02-11) | 171.59 (2020-03-16) | 29% | third | 2020-03-31, 203.39 | 4.0% | 2020-05-01, 245.20 | peak | +20.6% |  | 1x |
| 2020-02-19 | NTRA | 40.40 (2019-11-19) | 17.27 (2020-03-18) | 57% | third | 2020-03-31, 29.86 | 16.3% | 2020-05-07, 43.51 | peak | +45.7% |  | 1x |
| 2020-02-19 | 3690.HK | 14.67 (2020-01-15) | 9.33 (2020-03-19) | 36% | third | 2020-03-31, 12.08 | 8.0% | 2020-05-13, 15.24 | peak | +26.2% |  | 1x |
| 2020-02-19 | GOOGL | 75.47 (2020-02-19) | 52.17 (2020-03-23) | 31% | db | 2020-04-06, 58.56 | 7.6% | 2020-07-10, 76.17 | peak | +30.1% |  | 1x |
| 2020-02-19 | PGHN.SW | 755.96 (2020-02-19) | 447.55 (2020-03-23) | 41% | third | 2020-04-08, 570.20 | 3.5% | 2020-07-13, 761.33 | peak | +33.5% | yes | 2x |
| 2020-02-19 | WDAY | 224.30 (2019-07-11) | 113.87 (2020-03-18) | 49% | db | 2020-04-08, 142.11 | 18.3% | 2020-08-28, 243.88 | peak | +71.6% |  | 1x |
| 2020-02-19 | META | 220.94 (2020-01-29) | 144.51 (2020-03-16) | 35% | third | 2020-04-09, 173.40 | 2.0% | 2020-04-21, 169.05 | stop | -2.5% |  | 1x |
| 2020-02-19 | STMN.SW | 99.89 (2020-01-22) | 54.38 (2020-03-19) | 46% | third | 2020-04-09, 74.26 | 6.3% | 2020-05-04, 69.38 | stop | -6.6% |  | 1x |
| 2020-02-19 | XYZ | 85.24 (2020-02-19) | 38.09 (2020-03-20) | 55% | third | 2020-04-09, 59.21 | 9.1% | 2020-06-02, 88.00 | peak | +48.6% |  | 1x |
| 2020-02-19 | CRM | 188.73 (2020-02-19) | 121.63 (2020-03-16) | 36% | third | 2020-04-09, 151.23 | 4.8% | 2020-07-06, 193.47 | peak | +27.9% |  | 1x |
| 2020-02-19 | NOW | 71.54 (2020-02-19) | 49.91 (2020-04-03) | 30% | third | 2020-04-15, 59.18 | 3.5% | 2020-05-05, 74.13 | peak | +25.3% | yes | 2x |
| 2020-02-19 | SOBI.ST | 23.95 (2019-04-04) | 12.72 (2020-03-23) | 47% | third | 2020-04-15, 16.87 | 2.4% | 2020-09-17, 24.19 | peak | +43.4% |  | 1x |
| 2020-02-19 | INSM | 33.98 (2020-02-05) | 13.63 (2020-03-23) | 60% | db | 2020-04-17, 19.33 | 27.0% | 2020-09-16, 34.50 | peak | +78.5% |  | 1x |
| 2020-02-19 | P | 23.38 (2019-04-03) | 8.76 (2020-03-18) | 63% | third | 2020-04-27, 14.24 | 4.3% | 2020-05-01, 13.37 | stop | -6.1% |  | 1x |
| 2020-02-19 | KRX.IR | 65.11 (2020-02-19) | 41.38 (2020-03-19) | 36% | third | 2020-05-08, 51.48 | 4.2% | 2020-07-06, 65.19 | peak | +26.6% |  | 1x |
| 2020-02-19 | FUTU | 17.90 (2019-04-01) | 8.02 (2020-03-23) | 55% | third | 2020-05-11, 11.83 | 4.3% | 2020-06-02, 18.22 | peak | +54.1% |  | 1x |
| 2020-02-19 | EL.PA | 141.09 (2020-01-17) | 90.51 (2020-04-01) | 36% | third | 2020-05-12, 107.44 | 0.1% | 2020-05-13, 103.20 | stop | -3.9% |  | 1x |
| 2020-02-19 | IPN.PA | 130.92 (2019-03-19) | 37.46 (2020-03-18) | 71% | third | 2020-05-21, 69.37 | 1.1% | 2021-05-21, 97.20 | time | +40.1% | yes | 2x |
| 2025-02-19 | CRWD | 113.84 (2025-02-18) | 77.21 (2025-03-10) | 32% | third | 2025-04-11, 94.47 | 5.3% | 2025-05-23, 113.90 | peak | +20.6% |  | 1x |
| 2025-02-19 | AXON | 710.01 (2025-02-18) | 496.65 (2025-02-25) | 30% | third | 2025-04-14, 574.83 | 1.2% | 2025-04-17, 559.53 | stop | -2.7% |  | 1x |
| 2025-02-19 | NTRA | 177.00 (2025-02-05) | 132.23 (2025-04-08) | 25% | third | 2025-04-14, 148.45 | 0.9% | 2025-04-21, 142.23 | stop | -4.2% |  | 1x |
| 2025-02-19 | PLTR | 124.62 (2025-02-18) | 74.01 (2025-04-04) | 41% | third | 2025-04-15, 98.40 | 7.6% | 2025-04-21, 90.80 | stop | -7.7% | yes | 2x |
| 2025-02-19 | ZS | 242.49 (2024-02-27) | 174.67 (2025-04-04) | 28% | third | 2025-04-15, 204.64 | 3.6% | 2025-04-21, 193.70 | stop | -5.3% | yes | 2x |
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
| 2025-02-19 | RCL | 265.59 (2025-01-30) | 172.58 (2025-04-04) | 35% | third | 2025-04-25, 205.59 | 1.0% | 2025-06-06, 268.78 | peak | +30.7% |  | 1x |
| 2025-02-19 | NVDA | 148.80 (2025-01-06) | 93.92 (2025-04-04) | 37% | db | 2025-04-25, 110.55 | 12.7% | 2025-06-25, 153.69 | peak | +39.0% | yes | 2x |
| 2025-02-19 | SOFI | 18.03 (2025-01-23) | 9.50 (2025-04-08) | 47% | third | 2025-04-28, 13.20 | 6.5% | 2025-06-30, 18.21 | peak | +38.0% |  | 1x |
| 2025-02-19 | FIX | 547.07 (2025-01-22) | 295.15 (2025-04-04) | 46% | third | 2025-04-28, 392.59 | 3.4% | 2025-07-17, 548.51 | peak | +39.7% |  | 1x |
| 2025-02-19 | RDDT | 225.23 (2025-02-07) | 86.91 (2025-04-04) | 61% | db | 2025-04-29, 122.14 | 27.2% | 2025-08-13, 234.77 | peak | +92.2% |  | 1x |
| 2025-02-19 | FUTU | 123.97 (2024-10-07) | 73.63 (2025-04-10) | 41% | third | 2025-04-30, 90.85 | 0.5% | 2025-07-08, 128.47 | peak | +41.4% |  | 1x |
| 2025-02-19 | CRDO | 85.50 (2025-01-22) | 33.30 (2025-04-04) | 61% | db | 2025-05-02, 48.26 | 27.8% | 2025-06-18, 85.59 | peak | +77.4% |  | 1x |
| 2025-02-19 | META | 731.91 (2025-02-14) | 481.96 (2025-04-21) | 34% | third | 2025-05-02, 593.69 | 4.8% | 2025-06-30, 734.54 | peak | +23.7% | yes | 2x |
| 2025-02-19 | ANET | 129.82 (2025-01-22) | 64.37 (2025-04-04) | 50% | third | 2025-05-02, 91.02 | 5.3% | 2025-08-06, 138.78 | peak | +52.5% | yes | 2x |
| 2025-02-19 | NET | 176.50 (2025-02-13) | 97.08 (2025-04-04) | 45% | third | 2025-05-05, 124.64 | 0.9% | 2025-05-06, 122.29 | stop | -1.9% |  | 1x |
| 2025-02-19 | SN | 114.44 (2025-02-13) | 65.64 (2025-04-08) | 43% | third | 2025-05-05, 82.53 | 0.8% | 2025-05-06, 80.08 | stop | -3.0% |  | 1x |
| 2025-02-19 | AFRM | 80.98 (2025-02-18) | 35.75 (2025-04-04) | 56% | third | 2025-05-05, 52.09 | 2.4% | 2025-05-09, 46.41 | stop | -10.9% | yes | 2x |
| 2025-02-19 | DDOG | 168.65 (2024-12-06) | 87.00 (2025-04-08) | 48% | db | 2025-05-08, 109.22 | 18.6% | 2025-11-06, 190.82 | peak | +74.7% | yes | 2x |
| 2025-02-19 | IOT | 60.96 (2025-02-18) | 33.46 (2025-04-04) | 45% | third | 2025-05-09, 43.30 | 1.6% | 2025-06-10, 41.94 | stop | -3.1% |  | 1x |
| 2025-02-19 | ALAB | 145.81 (2024-12-26) | 52.94 (2025-04-04) | 64% | db | 2025-05-12, 80.28 | 32.2% | 2025-08-06, 174.39 | peak | +117.2% |  | 1x |
| 2025-02-19 | PDD | 157.57 (2024-05-24) | 88.35 (2025-04-10) | 44% | third | 2025-05-13, 119.45 | 6.7% | 2025-05-27, 102.98 | stop | -13.8% | yes | 2x |
| 2025-02-19 | BZ | 21.66 (2024-05-20) | 13.04 (2025-04-21) | 40% | third | 2025-05-13, 16.91 | 5.9% | 2025-08-21, 22.53 | peak | +33.2% | yes | 2x |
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
| NFLX | 2015 | 2011-12-30 | 2013-11-29 | +2463% |
| TSLA | 2020 | 2014-05-30 | 2014-06-30 | +2961% |
| SMCI | 2023 | 2014-04-30 | 2014-05-30 | +5426% |
| PLTR | 2024 | 2021-08-31 | 2023-05-31 | +1347% |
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
| VRT | 2023 | 2023-12-29 | 2023-12-29 | +686% |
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

- FMP symbols requested: 967; with income statements: 966; with ≥ 40 quarters (10y): 863; median first quarter: 2000-03-31; median earnings rows: 84
- Tickers with usable quarters: 966; median quarters per ticker: 84; earliest usable quarter overall: 1985-01-31

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
