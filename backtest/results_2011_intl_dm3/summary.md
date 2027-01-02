# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-02 02:18 UTC · 181 month-ends 2011-12-30 → 2026-12-31 · 1207 tickers with prices · 1229 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 13334 | +0.4% | +1.2% | +2.5% | +5.9% | 49% | +19.2% | +1.0% |
| 2 | 13533 | +0.1% | +0.3% | +1.0% | +2.5% | 48% | +15.8% | -2.3% |
| 3 | 13581 | +0.3% | +0.5% | +0.6% | +1.5% | 47% | +14.8% | -3.4% |
| 4 | 13654 | +0.2% | +0.7% | +1.3% | +2.8% | 50% | +16.1% | -2.0% |
| 5 | 13614 | +0.2% | +0.6% | +1.3% | +3.0% | 50% | +16.3% | -1.8% |
| 6 | 13597 | +0.4% | +1.1% | +2.3% | +4.8% | 52% | +18.1% | +0.0% |
| 7 | 13563 | +0.3% | +1.0% | +2.3% | +5.3% | 53% | +18.6% | +0.5% |
| 8 | 13537 | +0.6% | +1.7% | +3.5% | +6.7% | 53% | +20.0% | +1.8% |
| 9 | 13408 | +0.5% | +1.5% | +3.4% | +7.3% | 54% | +20.6% | +2.5% |
| 10 | 13188 | +0.7% | +2.2% | +4.3% | +8.7% | 55% | +22.1% | +3.9% |

Top decile minus bottom decile, 12M excess return: **+2.8 pp**; rank correlation of decile vs 12M excess: **0.73**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 125170 | 12.8% | 2.8% | 4.4% |
| Score decile 10 | 12207 | 17.9% | 4.6% | 6.8% |
| Score decile 1 | 12361 | 15.0% | 3.8% | 4.6% |
| Score top quintile ∩ buy state | 8857 | 18.0% | 4.9% | 6.5% |
| Score top decile ∩ buy state | 4589 | 18.6% | 5.8% | 7.6% |
| Financials lane top decile ∩ buy state | 760 | 15.3% | 1.3% | 2.9% |
| Current gates proxy | 11892 | 17.1% | 5.1% | 7.9% |
| Inflection (buy state + accelerating growth) | 15384 | 16.1% | 4.2% | 5.4% |
| Score top quintile ∩ buy state OR Inflection | 19679 | 15.9% | 3.8% | 5.2% |
| Buy state, any score (all tickers) | 48812 | 13.4% | 3.2% | 4.4% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +10.7% / 59% (n=6574)
- 2020–22: +3.8% / 48% (n=2707)
- 2023–26: +8.6% / 50% (n=2926)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 63445 | +0.5% / +0.2% | 51% | +1.4% / +0.5% | 52% | +5.7% / +0.9% | 51% | +0.1% | +0.5% |
| Caution | 33993 | +0.3% / +0.1% | 51% | +0.7% / -0.0% | 50% | +3.1% / -0.6% | 49% | -0.1% | -1.1% |
| Ignition | 16 | +3.1% / +1.4% | 62% | +8.8% / +0.3% | 50% | +26.6% / +4.6% | 60% | +3.3% | +23.0% |
| Pullback-buy | 284 | +0.4% / -0.5% | 48% | +2.1% / +0.1% | 50% | +8.4% / +1.7% | 52% | +0.2% | +3.7% |
| Breakout | 6605 | +0.3% / -0.0% | 50% | +0.7% / -0.5% | 49% | +6.3% / +0.8% | 51% | +0.1% | +2.6% |
| Confirmed trend | 46003 | +0.4% / +0.0% | 50% | +1.0% / -0.1% | 50% | +5.4% / +0.3% | 50% | +0.1% | +1.8% |
| Base | 52365 | +0.1% / -0.1% | 50% | +0.4% / -0.2% | 49% | +1.8% / -0.9% | 48% | -0.2% | -1.8% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 7054 | +0.7% | +2.2% | +9.1% | 57% |
| Caution | 4288 | +0.4% | +1.9% | +7.6% | 54% |
| Pullback-buy | 66 | +3.1% | +4.2% | +14.1% | 62% |
| Breakout | 1165 | +0.5% | +1.0% | +9.7% | 54% |
| Confirmed trend | 8186 | +0.7% | +2.0% | +8.9% | 54% |
| Base | 5867 | +0.6% | +1.2% | +5.4% | 53% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2011-12-30 → 2026-11-30 (180 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +15.5% | +19.2% | 0.85 | -20.6% | 55% | 5 |
| Financials lane: top quintile ∩ Buy state | +13.1% | +16.6% | 0.83 | -33.4% | 63% | 10 |
| Score top decile | +21.7% | +17.5% | 1.22 | -36.5% | 68% | 73 |
| Score top quintile ∩ Buy state | +21.8% | +17.3% | 1.24 | -34.0% | 68% | 52 |
| Score top decile ∩ Buy state | +24.7% | +18.7% | 1.28 | -28.6% | 68% | 27 |
| Score top decile ∩ Confirmed trend | +25.8% | +19.1% | 1.31 | -26.8% | 68% | 23 |
| Buy state only (all tickers) | +17.1% | +13.7% | 1.23 | -19.9% | 70% | 293 |
| Inflection (buy state + accelerating growth) | +20.0% | +15.7% | 1.25 | -31.1% | 67% | 92 |
| Score top quintile ∩ Buy state OR Inflection | +19.5% | +15.2% | 1.26 | -30.7% | 67% | 117 |
| Current gates proxy (beat≥2Q, rev≥20%) | +25.8% | +17.5% | 1.41 | -23.4% | 68% | 74 |
| 12-1 momentum top decile (all) | +24.5% | +17.9% | 1.33 | -22.9% | 72% | 112 |
| Scored universe (equal weight) | +17.3% | +14.5% | 1.18 | -25.8% | 69% | 745 |
| All tickers (equal weight) | +16.4% | +14.4% | 1.13 | -24.2% | 69% | 1119 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +24.0% | +18.2% | 1.28 | -23.3% | 64% | 27 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +24.6% | +18.5% | 1.29 | -24.2% | 63% | 23 |
| Score top decile + NDX storm-warning regime | +21.5% | +15.7% | 1.32 | -20.7% | 65% | 73 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +20.3% | +14.8% | 1.33 | -18.9% | 63% | 92 |
| Scored universe (equal weight) + NDX storm-warning regime | +17.0% | +13.0% | 1.29 | -18.4% | 67% | 745 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +24.2% | +18.4% | 1.28 | -21.3% | 64% | 27 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +24.7% | +18.6% | 1.29 | -22.5% | 63% | 23 |
| Score top decile + NDX storm-warning, all-or-nothing | +21.8% | +15.9% | 1.33 | -20.1% | 65% | 73 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +20.3% | +15.0% | 1.31 | -21.4% | 64% | 92 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +17.1% | +13.3% | 1.26 | -23.0% | 67% | 745 |
| S&P 500 | +12.4% | +13.9% | 0.91 | -24.8% | 66% |  |
| S&P 500 + NDX storm-warning regime | +12.3% | +12.5% | 0.99 | -19.1% | 63% |  |
| MSCI ACWI (ETF) | +10.9% | +13.6% | 0.83 | -25.7% | 66% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **1585** across 837 tickers (1242 episodes in names with fundamentals). Median gain 172%, median length 605 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 1585 | 95% | **80%** | 47% | 48% |
| Technical buy state (any) | with fundamentals | 1242 | 96% | **80%** | 47% | 48% |
| Score top quintile | with fundamentals | 1242 | 52% | **42%** | 34% |  |
| Score top quintile ∩ buy state | with fundamentals | 1242 | 45% | **32%** | 18% | 35% |
| Current gates proxy | with fundamentals | 1242 | 37% | **24%** | 17% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 1242 | 78% | **56%** | 30% | 39% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 1242 | 82% | **61%** | 33% | 41% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=1534): median drawdown from peak when the state first turned Caution/Exit **-18%**; median worst drawdown in the 12 months after the peak -38%; episodes with no Caution/Exit within the sample: 3%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2011 | 1 | 0% | 100% | 100% | 100% |
| 2012 | 113 | 32% | 51% | 57% | 90% |
| 2013 | 33 | 45% | 48% | 55% | 91% |
| 2014 | 16 | 44% | 50% | 62% | 94% |
| 2015 | 24 | 54% | 79% | 88% | 96% |
| 2016 | 89 | 34% | 67% | 71% | 88% |
| 2017 | 30 | 50% | 73% | 80% | 93% |
| 2018 | 30 | 70% | 90% | 93% | 100% |
| 2019 | 54 | 57% | 67% | 78% | 87% |
| 2020 | 412 | 18% | 45% | 48% | 70% |
| 2021 | 9 | 11% | 33% | 33% | 44% |
| 2022 | 124 | 51% | 65% | 69% | 79% |
| 2023 | 84 | 36% | 69% | 73% | 88% |
| 2024 | 87 | 41% | 71% | 79% | 91% |
| 2025 | 117 | 20% | 56% | 60% | 85% |
| 2026 | 19 | 0% | 0% | 0% | 5% |

**The 25 largest episodes (names with fundamentals):**

| Ticker | Start | Peak | Gain | Score+state flag | Captured | Inflection flag | Captured | Union caught | Exit drawdown |
|---|---|---|---:|---|---:|---|---:|---|---:|
| 5803.T | 2020-03-12 | 2026-05-13 | +12901% | 2025-02-28 | 5% | 2021-08-31 | 44% | yes | -40% |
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
| 5801.T | 2023-11-23 | 2026-05-26 | +2367% | – |  | – |  | no | -48% |
| ARGX.BR | 2016-12-22 | 2021-02-11 | +2362% | – |  | 2020-07-31 | 3% | no | -27% |
| RHM.DE | 2021-04-06 | 2025-09-24 | +2288% | 2025-05-30 | 0% | 2022-03-31 | 46% | yes | -16% |
| FTAI | 2022-06-13 | 2026-02-26 | +2252% | 2023-07-31 | 40% | 2023-01-31 | 61% | yes | -19% |
| CRS | 2022-07-01 | 2026-07-06 | +2249% | 2023-10-31 | 40% | 2023-01-31 | 54% | yes | -37% |
| ATI | 2020-03-12 | 2026-08-17 | +2218% | – |  | 2020-12-31 | 58% | yes | -29% |
| HWM | 2020-03-16 | 2026-08-18 | +2121% | 2024-02-29 | 16% | 2021-02-26 | 45% | yes | -16% |

## 7. Daily cadence — buy the day the confirmation prints (vs acting at month-ends)

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.


**Universe: core list + fintech add-on** (financials-lane names in the pooled growth top 5% with quality above the bottom quarter join the list; exclusions kept).

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +21.6% | -37.5% | 2026-11-20 | 1.17 | 1885 | 38% | +7.0% | -2.4% | 6% | 0% | 61 / 100 | 34.4 | 60 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +21.2% | -35.0% | 2026-11-20 | 1.19 | 1885 | 38% | +7.0% | -2.4% | 6% | 0% | 61 / 100 | 34.4 | 60 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +22.0% | -28.9% | 2018-12-24 | 1.23 | 1680 | 39% | +7.6% | -2.2% | 7% | 0% | 75 / 108 | 33.0 | 60 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +23.5% | -31.6% | 2026-11-20 | 1.25 | 1161 | 43% | +10.8% | -2.5% | 10% | 1% | 108 / 148 | 31.3 | 60 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +23.1% | -28.9% | 2026-11-20 | 1.27 | 1161 | 43% | +10.8% | -2.5% | 10% | 1% | 108 / 148 | 31.3 | 60 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.3% | -27.6% | 2023-03-13 | 1.26 | 1063 | 43% | +9.6% | -2.9% | 9% | 0% | 108 / 148 | 28.8 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +23.3% | -28.0% | 2018-12-24 | 1.22 | 977 | 47% | +13.0% | -1.4% | 11% | 1% | 129 / 175 | 31.3 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +23.0% | -27.1% | 2018-12-24 | 1.26 | 977 | 47% | +13.0% | -1.4% | 11% | 1% | 129 / 175 | 31.3 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +23.0% | -28.0% | 2023-03-13 | 1.26 | 977 | 48% | +12.9% | -1.2% | 11% | 1% | 129 / 175 | 31.3 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +21.6% | -27.6% | 2018-12-24 | 1.21 | 932 | 46% | +11.2% | -1.9% | 10% | 1% | 123 / 168 | 28.7 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +23.0% | -27.8% | 2018-12-24 | 1.31 | 1152 | 47% | +12.8% | -1.4% | 11% | 1% | 130 / 178 | 37.6 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +23.0% | -28.1% | 2018-12-24 | 1.32 | 1200 | 48% | +12.8% | -1.2% | 11% | 1% | 132 / 180 | 39.5 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +22.4% | -24.3% | 2023-03-13 | 1.31 | 942 | 49% | +24.9% | -0.7% | 14% | 4% | 187 / 323 | 55.7 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +22.9% | -25.6% | 2018-12-24 | 1.29 | 893 | 48% | +21.0% | -1.2% | 14% | 3% | 164 / 282 | 46.0 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +24.2% | -29.2% | 2026-11-25 | 1.28 | 968 | 47% | +14.7% | -1.3% | 11% | 2% | 134 / 192 | 34.1 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +23.9% | -28.6% | 2018-12-24 | 1.29 | 973 | 47% | +14.7% | -1.3% | 12% | 2% | 133 / 189 | 33.6 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +24.3% | -28.3% | 2018-12-24 | 1.30 | 986 | 47% | +15.8% | -1.6% | 11% | 2% | 133 / 189 | 34.1 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +20.7% | -27.6% | 2018-12-24 | 1.26 | 977 | 47% | +13.0% | -1.4% | 11% | 1% | 129 / 175 | 31.3 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +18.2% | -30.6% | 2019-03-04 | 1.17 | 977 | 47% | +13.0% | -1.4% | 11% | 1% | 129 / 175 | 31.3 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.3% | -30.9% | 2022-06-13 | 1.28 | 977 | 47% | +13.0% | -1.4% | 11% | 1% | 129 / 175 | 31.3 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +25.6% | -38.4% | 2022-06-13 | 1.22 | 977 | 47% | +13.0% | -1.4% | 11% | 1% | 129 / 175 | 31.3 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +19.6% | -27.3% | 2018-12-24 | 1.19 | 1005 | 48% | +9.3% | -0.6% | 9% | 1% | 107 / 153 | 28.2 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +21.8% | -27.1% | 2018-12-24 | 1.25 | 989 | 47% | +11.7% | -1.4% | 11% | 1% | 123 / 169 | 30.6 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +23.3% | -27.3% | 2018-12-24 | 1.27 | 819 | 45% | +12.6% | -2.3% | 10% | 1% | 118 / 167 | 25.0 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +22.1% | -27.1% | 2018-12-24 | 1.25 | 954 | 47% | +12.7% | -1.3% | 10% | 1% | 129 / 176 | 30.6 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +22.7% | -29.5% | 2023-02-24 | 1.27 | 866 | 46% | +13.3% | -1.8% | 11% | 1% | 129 / 176 | 27.8 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +21.9% | -30.6% | 2023-03-13 | 1.24 | 786 | 46% | +13.0% | -1.8% | 11% | 1% | 127 / 174 | 25.1 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +20.8% | -30.1% | 2023-02-24 | 1.18 | 634 | 48% | +12.9% | -0.7% | 10% | 1% | 128 / 176 | 20.4 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +27.2% | -27.0% | 2018-12-24 | 1.44 | 1198 | 48% | +15.4% | -0.7% | 12% | 1% | 123 / 168 | 36.8 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +27.0% | -27.0% | 2018-12-24 | 1.43 | 1198 | 49% | +15.0% | -0.8% | 12% | 1% | 123 / 168 | 36.8 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 2-session grace before a crash is confirmed | monthly EW | storm | +27.2% | -27.0% | 2018-12-24 | 1.44 | 1198 | 48% | +15.5% | -0.7% | 12% | 1% | 123 / 168 | 36.8 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 12%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +26.8% | -27.0% | 2018-12-24 | 1.43 | 1217 | 48% | +14.4% | -0.8% | 11% | 1% | 118 / 163 | 36.3 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 15%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +26.8% | -27.0% | 2018-12-24 | 1.43 | 1217 | 48% | +14.4% | -0.8% | 11% | 1% | 118 / 163 | 36.3 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt; PCB excuse in NASDAQ crashes 10% only, 1-session grace | monthly EW | storm | +27.7% | -27.0% | 2018-12-24 | 1.44 | 1187 | 49% | +16.9% | -0.6% | 13% | 1% | 128 / 174 | 37.7 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt; PCB excuse in NASDAQ crashes 10% only, 1-session grace | monthly EW | storm [executed one close later] | +27.7% | -27.0% | 2018-12-24 | 1.44 | 1187 | 50% | +16.6% | -0.3% | 13% | 1% | 128 / 174 | 37.7 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +18.5% | -24.7% | 2023-10-27 | 1.17 | 977 | 47% | +13.0% | -1.4% | 11% | 1% | 129 / 175 | 31.3 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +20.1% | -25.3% | 2023-02-21 | 1.23 | 977 | 47% | +13.0% | -1.4% | 11% | 1% | 129 / 175 | 31.3 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +18.8% | -27.7% | 2022-08-26 | 1.18 | 977 | 47% | +13.0% | -1.4% | 11% | 1% | 129 / 175 | 31.3 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +20.5% | -26.4% | 2019-01-16 | 1.24 | 977 | 47% | +13.0% | -1.4% | 11% | 1% | 129 / 175 | 31.3 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +28.1% | -31.1% | 2023-02-24 | 1.32 | 977 | 47% | +13.0% | -1.4% | 11% | 1% | 129 / 175 | 31.3 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +24.8% | -29.1% | 2023-02-24 | 1.28 | 977 | 47% | +13.0% | -1.4% | 11% | 1% | 129 / 175 | 31.3 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +24.2% | -28.4% | 2023-02-24 | 1.27 | 977 | 47% | +13.0% | -1.4% | 11% | 1% | 129 / 175 | 31.3 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +23.0% | -27.1% | 2018-12-24 | 1.28 | 1117 | 46% | +13.1% | -1.6% | 11% | 1% | 118 / 164 | 32.9 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +24.1% | -27.1% | 2018-12-24 | 1.31 | 1117 | 46% | +13.1% | -1.6% | 11% | 1% | 118 / 164 | 32.9 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +28.1% | -27.1% | 2018-12-24 | 1.41 | 1117 | 46% | +13.1% | -1.6% | 11% | 1% | 118 / 164 | 32.9 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +25.1% | -27.1% | 2018-12-24 | 1.33 | 1117 | 46% | +13.1% | -1.6% | 11% | 1% | 118 / 164 | 32.9 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +29.1% | -27.2% | 2020-04-03 | 1.43 | 1117 | 46% | +13.1% | -1.6% | 11% | 1% | 118 / 164 | 32.9 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +29.4% | -27.1% | 2018-12-24 | 1.44 | 1117 | 46% | +13.1% | -1.6% | 11% | 1% | 118 / 164 | 32.9 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +24.0% | -27.1% | 2018-12-24 | 1.30 | 1147 | 47% | +13.0% | -1.1% | 10% | 1% | 108 / 156 | 32.3 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +27.3% | -30.1% | 2020-04-03 | 1.39 | 1147 | 47% | +13.0% | -1.1% | 10% | 1% | 108 / 156 | 32.3 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +28.1% | -31.4% | 2020-04-03 | 1.39 | 1147 | 47% | +13.0% | -1.1% | 10% | 1% | 108 / 156 | 32.3 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +28.5% | -31.0% | 2020-04-03 | 1.41 | 1147 | 47% | +13.0% | -1.1% | 10% | 1% | 108 / 156 | 32.3 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +23.3% | -28.8% | 2023-03-13 | 1.24 | 1005 | 45% | +12.7% | -1.9% | 11% | 1% | 129 / 176 | 31.7 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +28.7% | -28.8% | 2023-03-13 | 1.38 | 1005 | 45% | +12.7% | -1.9% | 11% | 1% | 129 / 176 | 31.7 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +28.4% | -27.1% | 2018-12-24 | 1.39 | 977 | 47% | +13.0% | -1.4% | 11% | 1% | 129 / 175 | 31.3 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +22.7% | -31.1% | 2023-02-24 | 1.18 | 977 | 47% | +13.0% | -1.4% | 11% | 1% | 129 / 175 | 31.3 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +24.2% | -32.2% | 2023-10-27 | 1.23 | 977 | 47% | +13.0% | -1.4% | 11% | 1% | 129 / 175 | 31.3 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +22.5% | -31.1% | 2023-02-24 | 1.23 | 977 | 47% | +13.0% | -1.4% | 11% | 1% | 129 / 175 | 31.3 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +22.7% | -31.1% | 2023-02-24 | 1.18 | 977 | 47% | +13.0% | -1.4% | 11% | 1% | 129 / 175 | 31.3 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +24.1% | -31.1% | 2023-02-24 | 1.23 | 977 | 47% | +13.0% | -1.4% | 11% | 1% | 129 / 175 | 31.3 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +23.0% | -30.4% | 2023-10-27 | 1.21 | 977 | 47% | +13.0% | -1.4% | 11% | 1% | 129 / 175 | 31.3 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +28.4% | -30.4% | 2023-10-27 | 1.34 | 977 | 47% | +13.0% | -1.4% | 11% | 1% | 129 / 175 | 31.3 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +30.0% | -31.9% | 2023-10-27 | 1.39 | 977 | 47% | +13.0% | -1.4% | 11% | 1% | 129 / 175 | 31.3 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +28.3% | -27.2% | 2023-02-22 | 1.39 | 977 | 47% | +13.0% | -1.4% | 11% | 1% | 129 / 175 | 31.3 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +28.4% | -30.4% | 2023-10-27 | 1.34 | 977 | 47% | +13.0% | -1.4% | 11% | 1% | 129 / 175 | 31.3 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +29.9% | -30.4% | 2023-10-27 | 1.39 | 977 | 47% | +13.0% | -1.4% | 11% | 1% | 129 / 175 | 31.3 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +26.7% | -30.4% | 2023-10-27 | 1.33 | 977 | 47% | +13.0% | -1.4% | 11% | 1% | 129 / 175 | 31.3 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +28.0% | -30.4% | 2023-10-27 | 1.36 | 977 | 47% | +13.0% | -1.4% | 11% | 1% | 129 / 175 | 31.3 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +28.7% | -30.4% | 2023-10-27 | 1.37 | 977 | 47% | +13.0% | -1.4% | 11% | 1% | 129 / 175 | 31.3 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +29.3% | -30.4% | 2023-10-27 | 1.38 | 977 | 47% | +13.0% | -1.4% | 11% | 1% | 129 / 175 | 31.3 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm, 2x in V windows | +32.9% | -27.0% | 2018-12-24 | 1.56 | 1198 | 48% | +15.4% | -0.7% | 12% | 1% | 123 / 168 | 36.8 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +34.5% | -30.5% | 2023-10-27 | 1.55 | 1198 | 48% | +15.4% | -0.7% | 12% | 1% | 123 / 168 | 36.8 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed [executed one close later] | +33.5% | -31.3% | 2023-10-27 | 1.52 | 1198 | 49% | +15.0% | -0.8% | 12% | 1% | 123 / 168 | 36.8 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm, 2x in V windows | +33.7% | -27.0% | 2018-12-24 | 1.57 | 1187 | 49% | +16.9% | -0.6% | 13% | 1% | 129 / 174 | 37.8 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +35.4% | -30.3% | 2023-10-27 | 1.57 | 1187 | 49% | +16.9% | -0.6% | 13% | 1% | 129 / 174 | 37.8 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm, 2x in V windows | +33.0% | -28.4% | 2018-12-24 | 1.54 | 1162 | 48% | +16.9% | -0.6% | 13% | 1% | 133 / 180 | 38.2 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +34.7% | -30.3% | 2023-10-27 | 1.53 | 1162 | 48% | +16.9% | -0.6% | 13% | 1% | 133 / 180 | 38.2 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm, 2x in V windows | +32.2% | -31.4% | 2026-11-20 | 1.50 | 1204 | 47% | +16.4% | -1.3% | 13% | 1% | 129 / 177 | 39.0 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +33.8% | -31.4% | 2026-11-20 | 1.49 | 1204 | 47% | +16.4% | -1.3% | 13% | 1% | 129 / 177 | 39.0 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +31.1% | -30.5% | 2023-10-27 | 1.49 | 1198 | 48% | +15.4% | -0.7% | 12% | 1% | 123 / 168 | 36.8 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book [executed one close later] | +30.5% | -31.3% | 2023-10-27 | 1.47 | 1198 | 49% | +15.0% | -0.8% | 12% | 1% | 123 / 168 | 36.8 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +32.5% | -30.5% | 2023-10-27 | 1.52 | 1198 | 48% | +15.4% | -0.7% | 12% | 1% | 123 / 168 | 36.8 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book [executed one close later] | +31.8% | -31.3% | 2023-10-27 | 1.50 | 1198 | 49% | +15.0% | -0.8% | 12% | 1% | 123 / 168 | 36.8 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +33.3% | -30.5% | 2023-10-27 | 1.53 | 1198 | 48% | +15.4% | -0.7% | 12% | 1% | 123 / 168 | 36.8 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book [executed one close later] | +32.7% | -31.3% | 2023-10-27 | 1.51 | 1198 | 49% | +15.0% | -0.8% | 12% | 1% | 123 / 168 | 36.8 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +33.9% | -30.5% | 2023-10-27 | 1.55 | 1198 | 48% | +15.4% | -0.7% | 12% | 1% | 123 / 168 | 36.8 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +33.3% | -31.3% | 2023-10-27 | 1.53 | 1198 | 49% | +15.0% | -0.8% | 12% | 1% | 123 / 168 | 36.8 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt; PCB excuse in NASDAQ crashes 10% only, 1-session grace | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +34.8% | -30.4% | 2023-10-27 | 1.56 | 1187 | 49% | +16.9% | -0.6% | 13% | 1% | 128 / 174 | 37.7 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +23.0% | -30.8% | 2026-11-20 | 1.21 | 1107 | 47% | +13.4% | -0.8% | 11% | 1% | 132 / 178 | 35.9 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +22.4% | -29.3% | 2018-12-24 | 1.24 | 1107 | 47% | +13.4% | -0.8% | 11% | 1% | 132 / 178 | 35.9 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +21.7% | -27.9% | 2023-03-13 | 1.23 | 1115 | 47% | +11.8% | -1.2% | 10% | 0% | 123 / 167 | 34.1 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +24.5% | -38.2% | 2022-06-13 | 1.19 | 1107 | 47% | +13.4% | -0.8% | 11% | 1% | 132 / 178 | 35.9 | 60 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +28.8% | -29.3% | 2018-12-24 | 1.36 | 1107 | 47% | +13.4% | -0.8% | 11% | 1% | 132 / 178 | 35.9 | 60 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +23.2% | -35.1% | 2026-11-20 | 1.16 | 876 | 44% | +11.4% | -2.8% | 10% | 1% | 119 / 163 | 26.1 | 60 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +22.7% | -31.7% | 2026-11-20 | 1.18 | 876 | 44% | +11.4% | -2.8% | 10% | 1% | 119 / 163 | 26.1 | 60 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.4% | -29.7% | 2026-11-20 | 1.22 | 815 | 46% | +10.9% | -1.8% | 10% | 1% | 118 / 163 | 24.2 | 60 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +25.1% | -28.2% | 2023-03-13 | 1.28 | 953 | 51% | +16.5% | +0.5% | 12% | 1% | 153 / 202 | 35.2 | 60 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +24.4% | -27.3% | 2023-03-13 | 1.31 | 953 | 51% | +16.5% | +0.5% | 12% | 1% | 153 / 202 | 35.2 | 60 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +23.3% | -29.6% | 2023-03-13 | 1.24 | 970 | 50% | +14.8% | +0.0% | 11% | 1% | 151 / 188 | 33.3 | 60 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +21.6% | -26.7% | 2018-12-24 | 1.28 | 953 | 51% | +16.5% | +0.5% | 12% | 1% | 153 / 202 | 35.2 | 60 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.6% | -28.3% | 2019-02-13 | 1.17 | 953 | 51% | +16.5% | +0.5% | 12% | 1% | 153 / 202 | 35.2 | 60 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +22.5% | -31.9% | 2022-06-13 | 1.27 | 953 | 51% | +16.5% | +0.5% | 12% | 1% | 153 / 202 | 35.2 | 60 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +26.1% | -38.2% | 2022-06-13 | 1.22 | 953 | 51% | +16.5% | +0.5% | 12% | 1% | 153 / 202 | 35.2 | 60 |
| G6.Q75.G67 | daily | Caution/Exit | drift | storm | +23.3% | -37.7% | 2026-11-20 | 1.09 | 987 | 37% | +7.2% | -2.9% | 7% | 0% | 56 / 95 | 17.4 | 26 |
| G6.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +22.7% | -35.0% | 2026-11-20 | 1.10 | 987 | 37% | +7.2% | -2.9% | 7% | 0% | 56 / 95 | 17.4 | 26 |
| G6.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.6% | -33.4% | 2026-11-20 | 1.13 | 866 | 38% | +7.8% | -2.6% | 7% | 0% | 72 / 103 | 16.7 | 26 |
| G6.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.2% | -31.0% | 2023-03-13 | 1.26 | 557 | 43% | +12.7% | -2.8% | 11% | 0% | 98 / 142 | 14.9 | 26 |
| G6.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.4% | -30.6% | 2023-03-13 | 1.29 | 557 | 43% | +12.7% | -2.8% | 11% | 0% | 98 / 142 | 14.9 | 26 |
| G6.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.7% | -30.4% | 2023-03-13 | 1.22 | 501 | 43% | +10.4% | -3.7% | 10% | 0% | 99 / 142 | 13.4 | 26 |
| G6.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.7% | -28.3% | 2023-03-13 | 1.24 | 448 | 49% | +17.0% | -0.6% | 13% | 2% | 132 / 175 | 14.8 | 26 |
| G6.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.3% | -27.9% | 2023-03-13 | 1.29 | 448 | 49% | +17.0% | -0.6% | 13% | 2% | 132 / 175 | 14.8 | 26 |
| G6.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +27.2% | -27.7% | 2023-03-13 | 1.28 | 448 | 50% | +17.1% | -0.4% | 14% | 2% | 132 / 175 | 14.8 | 26 |
| G6.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.7% | -30.2% | 2023-10-26 | 1.17 | 420 | 47% | +12.7% | -1.9% | 12% | 1% | 126 / 165 | 13.1 | 26 |
| G6.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.7% | -27.5% | 2018-12-24 | 1.29 | 448 | 49% | +17.0% | -0.6% | 13% | 2% | 132 / 175 | 14.8 | 26 |
| G6.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.8% | -33.6% | 2019-03-04 | 1.20 | 448 | 49% | +17.0% | -0.6% | 13% | 2% | 132 / 175 | 14.8 | 26 |
| G6.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +25.4% | -33.9% | 2022-10-12 | 1.28 | 448 | 49% | +17.0% | -0.6% | 13% | 2% | 132 / 175 | 14.8 | 26 |
| G6.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +28.0% | -43.4% | 2022-10-12 | 1.22 | 448 | 49% | +17.0% | -0.6% | 13% | 2% | 132 / 175 | 14.8 | 26 |
| G6.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +32.5% | -27.5% | 2025-04-07 | 1.48 | 686 | 51% | +19.6% | +0.3% | 14% | 1% | 123 / 165 | 21.4 | 26 |
| G6.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +32.6% | -29.2% | 2025-04-07 | 1.48 | 686 | 52% | +19.1% | +0.7% | 15% | 1% | 123 / 165 | 21.4 | 26 |
| G6.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.2% | -31.7% | 2023-10-26 | 1.57 | 686 | 51% | +19.6% | +0.3% | 14% | 1% | 123 / 165 | 21.4 | 26 |
| G6.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +38.6% | -32.7% | 2023-10-26 | 1.54 | 686 | 52% | +19.1% | +0.7% | 15% | 1% | 123 / 165 | 21.4 | 26 |
| G6.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +25.3% | -30.7% | 2023-03-13 | 1.16 | 577 | 46% | +15.2% | -2.3% | 13% | 2% | 127 / 172 | 18.4 | 26 |
| G6.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +24.5% | -29.5% | 2023-03-13 | 1.19 | 577 | 46% | +15.2% | -2.3% | 13% | 2% | 127 / 172 | 18.4 | 26 |
| G6.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +23.3% | -31.2% | 2023-03-13 | 1.14 | 579 | 45% | +12.4% | -2.6% | 11% | 1% | 119 / 160 | 17.2 | 26 |
| G6.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +23.7% | -36.1% | 2023-10-26 | 1.02 | 441 | 44% | +12.5% | -3.3% | 11% | 1% | 117 / 156 | 13.0 | 26 |
| G6.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +23.6% | -35.4% | 2023-10-26 | 1.04 | 441 | 44% | +12.5% | -3.3% | 11% | 1% | 117 / 156 | 13.0 | 26 |
| G6.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -31.8% | 2026-12-17 | 1.02 | 411 | 47% | +12.0% | -2.0% | 11% | 1% | 119 / 156 | 12.1 | 26 |
| G6.Q75.G67 | month-end | Caution/Exit | drift | storm | +26.6% | -29.8% | 2023-03-13 | 1.19 | 499 | 47% | +17.4% | -1.2% | 12% | 2% | 151 / 190 | 17.5 | 26 |
| G6.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +25.5% | -28.3% | 2023-03-13 | 1.20 | 499 | 47% | +17.4% | -1.2% | 12% | 2% | 151 / 190 | 17.5 | 26 |
| G6.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +24.8% | -32.5% | 2023-03-13 | 1.14 | 509 | 47% | +14.7% | -1.4% | 12% | 2% | 123 / 175 | 16.4 | 26 |
| G6.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +22.6% | -28.9% | 2018-12-24 | 1.18 | 499 | 47% | +17.4% | -1.2% | 12% | 2% | 151 / 190 | 17.5 | 26 |
| G6.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.4% | -32.4% | 2019-02-21 | 1.07 | 499 | 47% | +17.4% | -1.2% | 12% | 2% | 151 / 190 | 17.5 | 26 |
| G6.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +23.3% | -34.4% | 2022-06-14 | 1.17 | 499 | 47% | +17.4% | -1.2% | 12% | 2% | 151 / 190 | 17.5 | 26 |
| G6.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +26.5% | -41.9% | 2022-06-14 | 1.13 | 499 | 47% | +17.4% | -1.2% | 12% | 2% | 151 / 190 | 17.5 | 26 |
| G6.U75.G67 | daily | Caution/Exit | drift | storm | +27.6% | -38.8% | 2026-11-20 | 1.17 | 761 | 35% | +7.9% | -3.2% | 7% | 0% | 52 / 93 | 13.1 | 19 |
| G6.U75.G67 | daily | Caution/Exit | monthly EW | storm | +27.2% | -36.2% | 2026-11-20 | 1.18 | 761 | 35% | +7.9% | -3.2% | 7% | 0% | 52 / 93 | 13.1 | 19 |
| G6.U75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.9% | -34.4% | 2026-11-20 | 1.15 | 661 | 38% | +8.4% | -2.8% | 7% | 0% | 68 / 102 | 12.5 | 19 |
| G6.U75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +30.5% | -37.7% | 2020-03-12 | 1.23 | 406 | 44% | +14.6% | -2.2% | 13% | 0% | 100 / 146 | 11.2 | 19 |
| G6.U75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +30.4% | -37.4% | 2020-03-12 | 1.27 | 406 | 44% | +14.6% | -2.2% | 13% | 0% | 100 / 146 | 11.2 | 19 |
| G6.U75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.4% | -45.9% | 2020-04-09 | 1.11 | 359 | 43% | +12.2% | -3.9% | 12% | 1% | 100 / 146 | 9.9 | 19 |
| G6.U75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +33.9% | -28.8% | 2023-02-22 | 1.34 | 340 | 53% | +20.5% | +1.6% | 15% | 1% | 134 / 180 | 11.6 | 19 |
| G6.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +33.5% | -28.3% | 2023-02-22 | 1.40 | 340 | 53% | +20.5% | +1.6% | 15% | 1% | 134 / 180 | 11.6 | 19 |
| G6.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +33.9% | -27.3% | 2023-02-22 | 1.41 | 340 | 54% | +20.6% | +2.6% | 14% | 1% | 134 / 180 | 11.6 | 19 |
| G6.U75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.4% | -32.0% | 2020-04-09 | 1.16 | 311 | 49% | +14.3% | -1.2% | 13% | 0% | 126 / 166 | 9.9 | 19 |
| G6.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +30.0% | -28.3% | 2023-02-22 | 1.38 | 340 | 53% | +20.5% | +1.6% | 15% | 1% | 134 / 180 | 11.6 | 19 |
| G6.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +26.2% | -33.6% | 2019-03-04 | 1.27 | 340 | 53% | +20.5% | +1.6% | 15% | 1% | 134 / 180 | 11.6 | 19 |
| G6.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +31.4% | -32.7% | 2022-10-12 | 1.40 | 340 | 53% | +20.5% | +1.6% | 15% | 1% | 134 / 180 | 11.6 | 19 |
| G6.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +35.1% | -43.1% | 2022-10-12 | 1.36 | 340 | 53% | +20.5% | +1.6% | 15% | 1% | 134 / 180 | 11.6 | 19 |
| G6.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +37.3% | -25.4% | 2025-04-07 | 1.55 | 546 | 54% | +22.8% | +1.6% | 15% | 1% | 122 / 166 | 17.1 | 19 |
| G6.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +37.6% | -27.4% | 2025-04-07 | 1.55 | 546 | 54% | +22.2% | +2.0% | 15% | 1% | 122 / 166 | 17.1 | 19 |
| G6.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +45.0% | -28.2% | 2023-10-26 | 1.65 | 546 | 54% | +22.8% | +1.6% | 15% | 1% | 122 / 166 | 17.1 | 19 |
| G6.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +44.4% | -29.0% | 2023-10-26 | 1.63 | 546 | 54% | +22.2% | +2.0% | 15% | 1% | 122 / 166 | 17.1 | 19 |
| G6.U75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +31.1% | -28.5% | 2023-02-22 | 1.29 | 439 | 51% | +19.4% | +0.2% | 15% | 2% | 134 / 184 | 15.0 | 19 |
| G6.U75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +30.4% | -27.3% | 2023-02-22 | 1.33 | 439 | 51% | +19.4% | +0.2% | 15% | 2% | 134 / 184 | 15.0 | 19 |
| G6.U75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.9% | -29.7% | 2023-02-24 | 1.23 | 444 | 48% | +14.8% | -1.8% | 13% | 0% | 124 / 167 | 13.7 | 19 |
| G6.U75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.8% | -31.4% | 2026-12-14 | 1.08 | 318 | 47% | +15.9% | -1.8% | 12% | 1% | 126 / 163 | 9.8 | 19 |
| G6.U75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +27.8% | -30.7% | 2016-02-09 | 1.10 | 318 | 47% | +15.9% | -1.8% | 12% | 1% | 126 / 163 | 9.8 | 19 |
| G6.U75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.2% | -34.2% | 2019-01-14 | 1.07 | 297 | 49% | +14.1% | -0.5% | 12% | 1% | 126 / 160 | 9.0 | 19 |
| G6.U75.G67 | month-end | Caution/Exit | drift | storm | +33.0% | -28.7% | 2025-04-07 | 1.33 | 388 | 49% | +21.9% | -0.0% | 14% | 1% | 153 / 200 | 14.3 | 19 |
| G6.U75.G67 | month-end | Caution/Exit | monthly EW | storm | +31.5% | -26.7% | 2023-02-22 | 1.35 | 388 | 49% | +21.9% | -0.0% | 14% | 1% | 153 / 200 | 14.3 | 19 |
| G6.U75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.9% | -30.8% | 2023-02-24 | 1.24 | 398 | 48% | +17.5% | -0.5% | 14% | 2% | 123 / 178 | 13.1 | 19 |
| G6.U75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +28.0% | -27.8% | 2018-12-24 | 1.32 | 388 | 49% | +21.9% | -0.0% | 14% | 1% | 153 / 200 | 14.3 | 19 |
| G6.U75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +24.3% | -34.9% | 2019-03-04 | 1.21 | 388 | 49% | +21.9% | -0.0% | 14% | 1% | 153 / 200 | 14.3 | 19 |
| G6.U75.G67 | month-end | Caution/Exit | monthly EW | trend half | +29.1% | -34.9% | 2022-06-14 | 1.32 | 388 | 49% | +21.9% | -0.0% | 14% | 1% | 153 / 200 | 14.3 | 19 |
| G6.U75.G67 | month-end | Caution/Exit | monthly EW | none | +33.0% | -42.1% | 2022-06-14 | 1.28 | 388 | 49% | +21.9% | -0.0% | 14% | 1% | 153 / 200 | 14.3 | 19 |
| G6.U100.G67 | daily | Caution/Exit | drift | storm | +25.9% | -38.4% | 2026-11-20 | 1.14 | 893 | 37% | +7.9% | -3.1% | 7% | 0% | 52 / 94 | 15.5 | 24 |
| G6.U100.G67 | daily | Caution/Exit | monthly EW | storm | +25.6% | -35.7% | 2026-11-20 | 1.16 | 893 | 37% | +7.9% | -3.1% | 7% | 0% | 52 / 94 | 15.5 | 24 |
| G6.U100.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.4% | -32.3% | 2026-11-20 | 1.13 | 778 | 38% | +8.4% | -2.7% | 7% | 0% | 68 / 102 | 14.8 | 24 |
| G6.U100.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +31.2% | -30.0% | 2023-03-13 | 1.31 | 485 | 46% | +14.4% | -1.6% | 13% | 1% | 108 / 151 | 13.8 | 24 |
| G6.U100.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +31.5% | -29.6% | 2023-03-13 | 1.36 | 485 | 46% | +14.4% | -1.6% | 13% | 1% | 108 / 151 | 13.8 | 24 |
| G6.U100.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.5% | -29.1% | 2023-03-13 | 1.25 | 432 | 44% | +12.5% | -3.0% | 12% | 1% | 108 / 152 | 12.3 | 24 |
| G6.U100.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +32.5% | -27.8% | 2023-02-24 | 1.36 | 406 | 52% | +19.8% | +1.3% | 16% | 1% | 139 / 184 | 14.1 | 24 |
| G6.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +32.4% | -27.4% | 2023-02-24 | 1.42 | 406 | 52% | +19.8% | +1.3% | 16% | 1% | 139 / 184 | 14.1 | 24 |
| G6.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +32.7% | -26.7% | 2023-03-13 | 1.43 | 406 | 53% | +19.9% | +2.1% | 15% | 1% | 139 / 184 | 14.1 | 24 |
| G6.U100.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.9% | -30.2% | 2026-11-20 | 1.23 | 378 | 48% | +14.4% | -1.1% | 14% | 1% | 128 / 171 | 12.3 | 24 |
| G6.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +28.8% | -27.4% | 2023-02-24 | 1.40 | 406 | 52% | +19.8% | +1.3% | 16% | 1% | 139 / 184 | 14.1 | 24 |
| G6.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +24.9% | -33.1% | 2019-03-06 | 1.28 | 406 | 52% | +19.8% | +1.3% | 16% | 1% | 139 / 184 | 14.1 | 24 |
| G6.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +29.7% | -34.0% | 2022-10-12 | 1.40 | 406 | 52% | +19.8% | +1.3% | 16% | 1% | 139 / 184 | 14.1 | 24 |
| G6.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +33.4% | -43.5% | 2022-10-12 | 1.36 | 406 | 52% | +19.8% | +1.3% | 16% | 1% | 139 / 184 | 14.1 | 24 |
| G6.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +37.1% | -24.4% | 2023-02-24 | 1.59 | 629 | 53% | +22.1% | +1.3% | 16% | 1% | 126 / 170 | 20.2 | 24 |
| G6.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +37.2% | -25.3% | 2025-04-07 | 1.59 | 629 | 54% | +21.5% | +1.9% | 16% | 1% | 126 / 170 | 20.2 | 24 |
| G6.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +44.5% | -29.9% | 2023-10-26 | 1.67 | 629 | 53% | +22.1% | +1.3% | 16% | 1% | 126 / 170 | 20.2 | 24 |
| G6.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +43.6% | -31.2% | 2023-10-26 | 1.65 | 629 | 54% | +21.5% | +1.9% | 16% | 1% | 126 / 170 | 20.2 | 24 |
| G6.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +29.4% | -28.8% | 2023-03-13 | 1.26 | 505 | 49% | +18.3% | -1.0% | 15% | 2% | 132 / 182 | 17.0 | 24 |
| G6.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.7% | -27.6% | 2023-03-13 | 1.30 | 505 | 49% | +18.3% | -1.0% | 15% | 2% | 132 / 182 | 17.0 | 24 |
| G6.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -29.7% | 2023-03-13 | 1.20 | 513 | 46% | +14.2% | -2.2% | 13% | 1% | 123 / 166 | 15.8 | 24 |
| G6.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.8% | -33.9% | 2026-12-14 | 1.06 | 383 | 46% | +14.8% | -1.8% | 12% | 1% | 125 / 164 | 11.9 | 24 |
| G6.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.8% | -31.5% | 2026-12-14 | 1.08 | 383 | 46% | +14.8% | -1.8% | 12% | 1% | 125 / 164 | 11.9 | 24 |
| G6.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.0% | -30.8% | 2026-12-17 | 1.02 | 357 | 47% | +13.2% | -1.8% | 12% | 1% | 126 / 162 | 11.0 | 24 |
| G6.U100.G67 | month-end | Caution/Exit | drift | storm | +30.2% | -28.8% | 2023-03-13 | 1.28 | 448 | 48% | +20.2% | -0.8% | 14% | 1% | 151 / 196 | 16.2 | 24 |
| G6.U100.G67 | month-end | Caution/Exit | monthly EW | storm | +28.8% | -27.2% | 2023-03-13 | 1.29 | 448 | 48% | +20.2% | -0.8% | 14% | 1% | 151 / 196 | 16.2 | 24 |
| G6.U100.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +26.5% | -31.9% | 2023-03-13 | 1.18 | 460 | 47% | +16.6% | -1.0% | 13% | 2% | 123 / 176 | 15.0 | 24 |
| G6.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.4% | -28.0% | 2018-12-24 | 1.26 | 448 | 48% | +20.2% | -0.8% | 14% | 1% | 151 / 196 | 16.2 | 24 |
| G6.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.7% | -34.4% | 2019-02-13 | 1.14 | 448 | 48% | +20.2% | -0.8% | 14% | 1% | 151 / 196 | 16.2 | 24 |
| G6.U100.G67 | month-end | Caution/Exit | monthly EW | trend half | +26.5% | -34.4% | 2022-06-14 | 1.25 | 448 | 48% | +20.2% | -0.8% | 14% | 1% | 151 / 196 | 16.2 | 24 |
| G6.U100.G67 | month-end | Caution/Exit | monthly EW | none | +30.3% | -42.0% | 2022-06-14 | 1.23 | 448 | 48% | +20.2% | -0.8% | 14% | 1% | 151 / 196 | 16.2 | 24 |
| G8.U75.G67 | daily | Caution/Exit | drift | storm | +27.3% | -36.0% | 2026-11-25 | 1.20 | 901 | 37% | +8.4% | -2.9% | 7% | 0% | 53 / 97 | 15.9 | 24 |
| G8.U75.G67 | daily | Caution/Exit | monthly EW | storm | +27.2% | -32.8% | 2026-11-25 | 1.23 | 901 | 37% | +8.4% | -2.9% | 7% | 0% | 53 / 97 | 15.9 | 24 |
| G8.U75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.1% | -29.0% | 2023-03-13 | 1.20 | 783 | 39% | +8.8% | -2.5% | 8% | 0% | 70 / 105 | 15.0 | 24 |
| G8.U75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.0% | -40.6% | 2020-03-12 | 1.20 | 513 | 44% | +14.2% | -2.3% | 13% | 1% | 100 / 149 | 14.0 | 24 |
| G8.U75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.3% | -40.3% | 2020-03-12 | 1.25 | 513 | 44% | +14.2% | -2.3% | 13% | 1% | 100 / 149 | 14.0 | 24 |
| G8.U75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.1% | -51.7% | 2020-04-09 | 1.08 | 457 | 42% | +12.3% | -3.7% | 12% | 0% | 100 / 148 | 12.4 | 24 |
| G8.U75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +32.1% | -26.6% | 2023-02-22 | 1.34 | 430 | 52% | +19.8% | +0.6% | 15% | 1% | 132 / 183 | 14.4 | 24 |
| G8.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +31.8% | -25.2% | 2023-02-22 | 1.39 | 430 | 52% | +19.8% | +0.6% | 15% | 1% | 132 / 183 | 14.4 | 24 |
| G8.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +31.6% | -26.4% | 2023-02-22 | 1.39 | 430 | 51% | +19.7% | +1.4% | 14% | 1% | 132 / 183 | 14.4 | 24 |
| G8.U75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.8% | -46.2% | 2019-11-20 | 1.13 | 395 | 48% | +14.8% | -1.2% | 14% | 0% | 124 / 171 | 12.4 | 24 |
| G8.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +28.3% | -27.5% | 2018-12-24 | 1.38 | 430 | 52% | +19.8% | +0.6% | 15% | 1% | 132 / 183 | 14.4 | 24 |
| G8.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +24.6% | -33.9% | 2019-03-06 | 1.26 | 430 | 52% | +19.8% | +0.6% | 15% | 1% | 132 / 183 | 14.4 | 24 |
| G8.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +30.4% | -28.8% | 2018-12-24 | 1.41 | 430 | 52% | +19.8% | +0.6% | 15% | 1% | 132 / 183 | 14.4 | 24 |
| G8.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +35.4% | -34.3% | 2020-03-19 | 1.39 | 430 | 52% | +19.8% | +0.6% | 15% | 1% | 132 / 183 | 14.4 | 24 |
| G8.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +36.3% | -25.1% | 2025-04-07 | 1.57 | 650 | 52% | +21.5% | +0.6% | 15% | 1% | 120 / 168 | 20.0 | 24 |
| G8.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +35.9% | -27.0% | 2025-04-07 | 1.55 | 650 | 53% | +20.9% | +1.4% | 15% | 1% | 120 / 168 | 20.0 | 24 |
| G8.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +43.8% | -27.4% | 2023-10-27 | 1.65 | 650 | 52% | +21.5% | +0.6% | 15% | 1% | 120 / 168 | 20.0 | 24 |
| G8.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +42.4% | -28.9% | 2023-10-27 | 1.61 | 650 | 53% | +20.9% | +1.4% | 15% | 1% | 120 / 168 | 20.0 | 24 |
| G8.U75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +30.1% | -27.2% | 2026-11-20 | 1.29 | 514 | 52% | +19.2% | +0.6% | 14% | 2% | 134 / 186 | 17.4 | 24 |
| G8.U75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +29.6% | -26.5% | 2018-12-24 | 1.33 | 514 | 52% | +19.2% | +0.6% | 14% | 2% | 134 / 186 | 17.4 | 24 |
| G8.U75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +27.4% | -25.9% | 2023-02-24 | 1.26 | 520 | 49% | +15.3% | -0.6% | 13% | 1% | 124 / 169 | 16.1 | 24 |
| G8.U75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.9% | -32.1% | 2026-12-14 | 1.15 | 394 | 48% | +15.5% | -0.9% | 12% | 1% | 126 / 166 | 12.0 | 24 |
| G8.U75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +28.1% | -27.8% | 2026-12-14 | 1.19 | 394 | 48% | +15.5% | -0.9% | 12% | 1% | 126 / 166 | 12.0 | 24 |
| G8.U75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.5% | -36.2% | 2019-01-14 | 1.13 | 370 | 50% | +13.7% | -0.2% | 12% | 1% | 126 / 163 | 11.1 | 24 |
| G8.U75.G67 | month-end | Caution/Exit | drift | storm | +31.2% | -27.8% | 2026-11-20 | 1.31 | 448 | 51% | +21.7% | +0.9% | 14% | 1% | 153 / 203 | 16.8 | 24 |
| G8.U75.G67 | month-end | Caution/Exit | monthly EW | storm | +30.4% | -25.7% | 2023-03-13 | 1.34 | 448 | 51% | +21.7% | +0.9% | 14% | 1% | 153 / 203 | 16.8 | 24 |
| G8.U75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.8% | -29.1% | 2018-11-20 | 1.26 | 456 | 50% | +18.0% | +0.0% | 14% | 1% | 150 / 183 | 15.4 | 24 |
| G8.U75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.8% | -27.7% | 2018-12-24 | 1.31 | 448 | 51% | +21.7% | +0.9% | 14% | 1% | 153 / 203 | 16.8 | 24 |
| G8.U75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +23.0% | -34.7% | 2019-03-06 | 1.19 | 448 | 51% | +21.7% | +0.9% | 14% | 1% | 153 / 203 | 16.8 | 24 |
| G8.U75.G67 | month-end | Caution/Exit | monthly EW | trend half | +27.5% | -35.7% | 2022-06-14 | 1.29 | 448 | 51% | +21.7% | +0.9% | 14% | 1% | 153 / 203 | 16.8 | 24 |
| G8.U75.G67 | month-end | Caution/Exit | monthly EW | none | +31.5% | -42.4% | 2022-06-14 | 1.26 | 448 | 51% | +21.7% | +0.9% | 14% | 1% | 153 / 203 | 16.8 | 24 |
| G5.U75.G67 | daily | Caution/Exit | drift | storm | +27.4% | -39.9% | 2026-11-25 | 1.13 | 676 | 36% | +8.5% | -3.2% | 8% | 0% | 50 / 94 | 11.9 | 16 |
| G5.U75.G67 | daily | Caution/Exit | monthly EW | storm | +27.1% | -36.6% | 2026-11-25 | 1.15 | 676 | 36% | +8.5% | -3.2% | 8% | 0% | 50 / 94 | 11.9 | 16 |
| G5.U75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -33.1% | 2026-11-20 | 1.11 | 587 | 39% | +8.9% | -2.6% | 8% | 0% | 66 / 103 | 11.3 | 16 |
| G5.U75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +32.5% | -39.3% | 2020-03-12 | 1.27 | 361 | 45% | +16.3% | -1.8% | 14% | 1% | 106 / 151 | 10.3 | 16 |
| G5.U75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +32.6% | -39.1% | 2020-03-12 | 1.31 | 361 | 45% | +16.3% | -1.8% | 14% | 1% | 106 / 151 | 10.3 | 16 |
| G5.U75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.8% | -46.1% | 2020-04-09 | 1.12 | 319 | 44% | +13.5% | -3.9% | 13% | 1% | 104 / 150 | 9.1 | 16 |
| G5.U75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +35.9% | -29.3% | 2023-02-22 | 1.37 | 300 | 54% | +22.9% | +1.9% | 17% | 1% | 141 / 186 | 10.5 | 16 |
| G5.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +35.5% | -28.9% | 2023-02-22 | 1.43 | 300 | 54% | +22.9% | +1.9% | 17% | 1% | 141 / 186 | 10.5 | 16 |
| G5.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +36.0% | -28.1% | 2023-02-22 | 1.44 | 300 | 54% | +23.2% | +2.3% | 16% | 1% | 141 / 186 | 10.5 | 16 |
| G5.U75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.7% | -32.9% | 2018-12-24 | 1.16 | 275 | 50% | +16.1% | -0.2% | 14% | 1% | 127 / 173 | 9.1 | 16 |
| G5.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +31.6% | -29.2% | 2018-12-24 | 1.41 | 300 | 54% | +22.9% | +1.9% | 17% | 1% | 141 / 186 | 10.5 | 16 |
| G5.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +27.4% | -35.6% | 2019-03-27 | 1.30 | 300 | 54% | +22.9% | +1.9% | 17% | 1% | 141 / 186 | 10.5 | 16 |
| G5.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +33.0% | -33.4% | 2022-10-12 | 1.43 | 300 | 54% | +22.9% | +1.9% | 17% | 1% | 141 / 186 | 10.5 | 16 |
| G5.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +37.0% | -43.7% | 2022-10-12 | 1.39 | 300 | 54% | +22.9% | +1.9% | 17% | 1% | 141 / 186 | 10.5 | 16 |
| G5.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +38.3% | -26.4% | 2018-12-24 | 1.56 | 509 | 53% | +24.0% | +1.2% | 16% | 1% | 121 / 167 | 16.0 | 16 |
| G5.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +39.1% | -27.8% | 2025-04-07 | 1.58 | 509 | 54% | +23.4% | +1.6% | 16% | 1% | 121 / 167 | 16.0 | 16 |
| G5.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +44.5% | -26.4% | 2018-12-24 | 1.64 | 509 | 53% | +24.0% | +1.2% | 16% | 1% | 121 / 167 | 16.0 | 16 |
| G5.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +44.7% | -27.8% | 2025-04-07 | 1.64 | 509 | 54% | +23.4% | +1.6% | 16% | 1% | 121 / 167 | 16.0 | 16 |
| G5.U75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +31.8% | -28.9% | 2025-04-07 | 1.28 | 387 | 50% | +20.6% | +0.2% | 17% | 2% | 137 / 185 | 13.3 | 16 |
| G5.U75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +31.1% | -27.4% | 2018-12-24 | 1.33 | 387 | 50% | +20.6% | +0.2% | 17% | 2% | 137 / 185 | 13.3 | 16 |
| G5.U75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +27.1% | -29.0% | 2023-02-24 | 1.21 | 390 | 49% | +15.7% | -0.9% | 14% | 1% | 126 / 170 | 12.3 | 16 |
| G5.U75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +29.5% | -30.8% | 2026-12-14 | 1.11 | 289 | 46% | +17.1% | -1.8% | 13% | 1% | 119 / 166 | 9.2 | 16 |
| G5.U75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +29.5% | -30.7% | 2016-02-09 | 1.13 | 289 | 46% | +17.1% | -1.8% | 13% | 1% | 119 / 166 | 9.2 | 16 |
| G5.U75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +27.3% | -34.4% | 2019-01-14 | 1.09 | 272 | 49% | +15.0% | -0.6% | 13% | 1% | 125 / 163 | 8.6 | 16 |
| G5.U75.G67 | month-end | Caution/Exit | drift | storm | +33.2% | -30.4% | 2025-04-07 | 1.31 | 342 | 49% | +23.1% | -0.2% | 15% | 1% | 153 / 201 | 12.7 | 16 |
| G5.U75.G67 | month-end | Caution/Exit | monthly EW | storm | +31.5% | -28.4% | 2025-04-07 | 1.33 | 342 | 49% | +23.1% | -0.2% | 15% | 1% | 153 / 201 | 12.7 | 16 |
| G5.U75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.3% | -30.0% | 2023-02-24 | 1.20 | 354 | 47% | +17.8% | -0.7% | 14% | 2% | 123 / 179 | 11.7 | 16 |
| G5.U75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +28.0% | -28.8% | 2018-12-24 | 1.31 | 342 | 49% | +23.1% | -0.2% | 15% | 1% | 153 / 201 | 12.7 | 16 |
| G5.U75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +24.3% | -36.3% | 2019-03-04 | 1.20 | 342 | 49% | +23.1% | -0.2% | 15% | 1% | 153 / 201 | 12.7 | 16 |
| G5.U75.G67 | month-end | Caution/Exit | monthly EW | trend half | +29.2% | -33.6% | 2022-06-14 | 1.31 | 342 | 49% | +23.1% | -0.2% | 15% | 1% | 153 / 201 | 12.7 | 16 |
| G5.U75.G67 | month-end | Caution/Exit | monthly EW | none | +33.2% | -40.6% | 2022-06-14 | 1.27 | 342 | 49% | +23.1% | -0.2% | 15% | 1% | 153 / 201 | 12.7 | 16 |
| G4.G67 | daily | Caution/Exit | drift | storm | +25.0% | -36.8% | 2026-11-20 | 1.10 | 894 | 39% | +8.6% | -2.7% | 8% | 0% | 58 / 100 | 16.6 | 23 |
| G4.G67 | daily | Caution/Exit | monthly EW | storm | +24.3% | -35.2% | 2023-03-13 | 1.11 | 894 | 39% | +8.6% | -2.7% | 8% | 0% | 58 / 100 | 16.6 | 23 |
| G4.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.9% | -35.8% | 2023-03-13 | 1.10 | 787 | 41% | +8.9% | -2.4% | 8% | 0% | 75 / 108 | 15.8 | 23 |
| G4.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +32.2% | -35.3% | 2023-03-13 | 1.35 | 508 | 46% | +14.9% | -1.6% | 12% | 0% | 108 / 150 | 14.4 | 23 |
| G4.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +31.2% | -35.3% | 2023-03-13 | 1.37 | 508 | 46% | +14.9% | -1.6% | 12% | 0% | 108 / 150 | 14.4 | 23 |
| G4.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.9% | -35.1% | 2023-03-13 | 1.21 | 451 | 46% | +11.9% | -2.2% | 12% | 1% | 110 / 151 | 12.9 | 23 |
| G4.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +31.0% | -34.7% | 2023-03-13 | 1.30 | 420 | 51% | +18.9% | +0.3% | 16% | 1% | 136 / 184 | 14.7 | 23 |
| G4.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +30.3% | -34.2% | 2023-03-13 | 1.35 | 420 | 51% | +18.9% | +0.3% | 16% | 1% | 136 / 184 | 14.7 | 23 |
| G4.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +30.7% | -35.0% | 2023-03-13 | 1.36 | 420 | 51% | +19.0% | +0.6% | 15% | 2% | 136 / 184 | 14.7 | 23 |
| G4.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.4% | -38.2% | 2023-02-27 | 1.15 | 389 | 49% | +14.1% | -0.2% | 14% | 1% | 132 / 175 | 12.9 | 23 |
| G4.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +27.2% | -33.9% | 2023-02-24 | 1.35 | 420 | 51% | +18.9% | +0.3% | 16% | 1% | 136 / 184 | 14.7 | 23 |
| G4.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +23.8% | -37.6% | 2019-02-26 | 1.26 | 420 | 51% | +18.9% | +0.3% | 16% | 1% | 136 / 184 | 14.7 | 23 |
| G4.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +28.0% | -36.7% | 2022-10-12 | 1.35 | 420 | 51% | +18.9% | +0.3% | 16% | 1% | 136 / 184 | 14.7 | 23 |
| G4.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +30.7% | -46.5% | 2022-10-12 | 1.27 | 420 | 51% | +18.9% | +0.3% | 16% | 1% | 136 / 184 | 14.7 | 23 |
| G4.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +36.2% | -27.6% | 2023-03-13 | 1.57 | 646 | 52% | +21.5% | +0.5% | 16% | 1% | 128 / 172 | 21.0 | 23 |
| G4.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +37.0% | -28.6% | 2023-03-13 | 1.59 | 646 | 53% | +21.0% | +1.1% | 16% | 1% | 128 / 172 | 21.0 | 23 |
| G4.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +43.0% | -28.7% | 2023-02-24 | 1.65 | 646 | 52% | +21.5% | +0.5% | 16% | 1% | 128 / 172 | 21.0 | 23 |
| G4.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +43.2% | -29.7% | 2023-10-26 | 1.65 | 646 | 53% | +21.0% | +1.1% | 16% | 1% | 128 / 172 | 21.0 | 23 |
| G4.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.6% | -33.1% | 2023-03-13 | 1.23 | 529 | 49% | +17.6% | -0.5% | 15% | 2% | 138 / 184 | 18.1 | 23 |
| G4.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.6% | -32.0% | 2023-03-13 | 1.27 | 529 | 49% | +17.6% | -0.5% | 15% | 2% | 138 / 184 | 18.1 | 23 |
| G4.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +24.2% | -34.5% | 2023-03-13 | 1.15 | 532 | 48% | +14.4% | -1.4% | 13% | 1% | 131 / 171 | 16.9 | 23 |
| G4.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.4% | -34.9% | 2016-02-09 | 1.07 | 402 | 46% | +15.1% | -1.5% | 12% | 1% | 124 / 166 | 12.8 | 23 |
| G4.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.7% | -35.7% | 2016-02-09 | 1.07 | 402 | 46% | +15.1% | -1.5% | 12% | 1% | 124 / 166 | 12.8 | 23 |
| G4.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.1% | -34.4% | 2016-02-09 | 0.98 | 381 | 48% | +13.1% | -0.9% | 11% | 2% | 125 / 162 | 11.9 | 23 |
| G4.G67 | month-end | Caution/Exit | drift | storm | +28.8% | -31.2% | 2023-03-13 | 1.23 | 462 | 51% | +20.6% | +1.0% | 14% | 2% | 153 / 204 | 17.4 | 23 |
| G4.G67 | month-end | Caution/Exit | monthly EW | storm | +27.7% | -29.6% | 2023-03-13 | 1.26 | 462 | 51% | +20.6% | +1.0% | 14% | 2% | 153 / 204 | 17.4 | 23 |
| G4.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +26.3% | -35.2% | 2023-03-13 | 1.18 | 474 | 49% | +17.3% | -0.5% | 13% | 2% | 124 / 184 | 16.1 | 23 |
| G4.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.5% | -29.6% | 2018-12-24 | 1.25 | 462 | 51% | +20.6% | +1.0% | 14% | 2% | 153 / 204 | 17.4 | 23 |
| G4.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.0% | -35.6% | 2019-02-13 | 1.14 | 462 | 51% | +20.6% | +1.0% | 14% | 2% | 153 / 204 | 17.4 | 23 |
| G4.G67 | month-end | Caution/Exit | monthly EW | trend half | +25.2% | -35.1% | 2022-06-14 | 1.23 | 462 | 51% | +20.6% | +1.0% | 14% | 2% | 153 / 204 | 17.4 | 23 |
| G4.G67 | month-end | Caution/Exit | monthly EW | none | +28.7% | -41.7% | 2022-06-14 | 1.18 | 462 | 51% | +20.6% | +1.0% | 14% | 2% | 153 / 204 | 17.4 | 23 |
| S&P 500 | | | | | +12.3% | -33.9% | 2020-03-23 | 0.78 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | G6.Q75.G67 | G6.U75.G67 | G6.U100.G67 | G8.U75.G67 | G5.U75.G67 | G4.G67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +27.1% | +17.7% | +24.7% | +27.1% | +25.2% | +28.3% | +37.8% | +13.4% |
| 2013 | +42.8% | +43.9% | +49.0% | +51.1% | +45.9% | +51.3% | +48.0% | +29.6% |
| 2014 | +10.9% | +21.2% | +24.4% | +26.1% | +25.2% | +31.6% | +12.5% | +11.4% |
| 2015 | +18.6% | +20.8% | +18.3% | +18.3% | +23.0% | +19.4% | +19.8% | -0.7% |
| 2016 | +4.4% | +1.0% | +11.2% | +9.6% | +7.1% | +14.4% | +11.0% | +9.5% |
| 2017 | +59.7% | +80.3% | +76.8% | +78.0% | +68.9% | +78.0% | +70.2% | +19.4% |
| 2018 | +2.3% | +5.9% | +26.2% | +20.2% | +25.1% | +17.9% | +10.2% | -6.2% |
| 2019 | +48.9% | +48.7% | +44.7% | +55.2% | +35.0% | +41.2% | +55.2% | +28.9% |
| 2020 | +58.2% | +96.5% | +125.3% | +113.5% | +105.0% | +147.8% | +112.8% | +16.3% |
| 2021 | +33.1% | +34.3% | +45.1% | +39.2% | +54.8% | +37.0% | +27.7% | +26.9% |
| 2022 | -16.4% | -17.3% | -19.6% | -17.7% | -16.3% | -19.6% | -22.1% | -19.4% |
| 2023 | +20.7% | +25.4% | +35.7% | +30.7% | +31.9% | +41.2% | +30.5% | +24.2% |
| 2024 | +35.1% | +45.2% | +50.3% | +46.1% | +51.7% | +56.6% | +46.5% | +23.3% |
| 2025 | +24.6% | +20.8% | +26.8% | +30.0% | +24.6% | +24.7% | +28.5% | +16.4% |
| 2026 | +2.2% | +9.4% | +14.6% | +7.0% | +10.3% | +22.3% | +14.1% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | G6.Q75.G67 | G6.U75.G67 | G6.U100.G67 | G8.U75.G67 | G5.U75.G67 | G4.G67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +19.7% | +6.9% | +14.6% | +14.1% | +10.3% | +15.3% | +9.9% | +13.4% |
| 2013 | +46.2% | +47.6% | +51.3% | +53.1% | +49.8% | +50.6% | +48.8% | +29.6% |
| 2014 | +15.5% | +15.0% | +17.2% | +18.2% | +18.7% | +23.0% | +20.2% | +11.4% |
| 2015 | +20.7% | +18.1% | +15.9% | +16.6% | +18.9% | +15.2% | +20.8% | -0.7% |
| 2016 | +2.9% | +0.6% | +12.4% | +8.8% | +15.3% | +12.8% | +10.6% | +9.5% |
| 2017 | +52.1% | +66.5% | +71.8% | +72.2% | +69.0% | +72.3% | +68.7% | +19.4% |
| 2018 | +1.2% | +7.3% | +27.7% | +20.1% | +27.0% | +24.7% | +11.6% | -6.2% |
| 2019 | +57.8% | +60.0% | +57.3% | +54.6% | +56.1% | +56.2% | +65.2% | +28.9% |
| 2020 | +69.8% | +95.1% | +110.2% | +92.3% | +98.0% | +116.7% | +89.3% | +16.3% |
| 2021 | +32.1% | +34.6% | +41.3% | +39.0% | +43.9% | +30.3% | +21.6% | +26.9% |
| 2022 | -16.3% | -18.5% | -18.2% | -17.7% | -17.4% | -18.5% | -18.9% | -19.4% |
| 2023 | +18.3% | +24.8% | +41.2% | +35.4% | +36.6% | +39.5% | +30.9% | +24.2% |
| 2024 | +40.3% | +46.2% | +50.4% | +48.5% | +47.8% | +55.6% | +50.9% | +23.3% |
| 2025 | +27.1% | +17.8% | +18.6% | +22.0% | +26.4% | +19.8% | +24.0% | +16.4% |
| 2026 | +10.0% | +6.4% | +8.3% | -1.2% | -0.5% | +9.6% | +4.5% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | G6.Q75.G67 | G6.U75.G67 | G6.U100.G67 | G8.U75.G67 | G5.U75.G67 | G4.G67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +27.4% | +17.8% | +24.8% | +26.9% | +24.8% | +28.2% | +39.1% | +13.4% |
| 2013 | +44.8% | +45.6% | +50.1% | +51.5% | +47.0% | +52.5% | +51.7% | +29.6% |
| 2014 | +14.5% | +30.0% | +35.8% | +35.0% | +34.7% | +43.7% | +21.3% | +11.4% |
| 2015 | +19.6% | +23.5% | +20.9% | +20.6% | +24.6% | +22.4% | +21.8% | -0.7% |
| 2016 | +2.8% | -1.8% | +7.2% | +6.3% | +4.6% | +10.1% | +7.7% | +9.5% |
| 2017 | +61.0% | +82.1% | +77.6% | +78.7% | +69.7% | +78.4% | +71.9% | +19.4% |
| 2018 | +2.1% | +5.5% | +24.9% | +19.5% | +25.8% | +17.3% | +9.5% | -6.2% |
| 2019 | +48.3% | +46.4% | +42.7% | +52.8% | +33.1% | +39.8% | +53.1% | +28.9% |
| 2020 | +60.8% | +104.0% | +134.1% | +121.3% | +111.0% | +155.5% | +123.2% | +16.3% |
| 2021 | +34.0% | +32.8% | +43.2% | +36.8% | +52.7% | +35.7% | +25.6% | +26.9% |
| 2022 | -16.7% | -17.9% | -20.0% | -18.2% | -16.7% | -20.0% | -22.5% | -19.4% |
| 2023 | +19.2% | +25.0% | +35.7% | +30.5% | +32.0% | +41.1% | +30.7% | +24.2% |
| 2024 | +37.2% | +45.0% | +49.5% | +45.2% | +51.7% | +55.9% | +46.0% | +23.3% |
| 2025 | +23.2% | +17.1% | +22.8% | +26.6% | +21.5% | +20.7% | +25.4% | +16.4% |
| 2026 | +1.3% | +9.4% | +14.5% | +5.9% | +9.5% | +22.5% | +13.9% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +60.8% | +95.7% | +18.3% | +56.3% |  | +57.8% |
| G15.Q75.G67 | daily | monthly EW | storm | +60.5% | +93.2% | +19.3% | +55.0% |  | +57.0% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +63.0% | +107.5% | +18.7% | +48.0% |  | +59.3% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +63.4% | +104.3% | +19.3% | +47.7% |  | +58.7% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +59.3% | +98.9% | +20.1% | +46.9% |  | +56.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +59.8% | +96.0% | +21.6% | +46.5% |  | +56.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +58.2% | +93.4% | +21.9% | +45.8% |  | +54.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +63.0% | +96.4% | +22.5% | +44.7% |  | +56.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +63.5% | +99.6% | +21.5% | +45.1% |  | +57.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +58.1% | +99.9% | +18.1% | +43.6% |  | +54.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +58.8% | +104.5% | +22.8% | +47.2% |  | +58.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +63.1% | +116.2% | +20.8% | +49.0% |  | +62.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +61.6% | +111.7% | +20.4% | +47.2% |  | +60.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +67.1% | +114.1% | +18.7% | +45.6% |  | +61.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +40.9% | +76.1% | +18.8% | +32.7% |  | +42.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +23.9% | +57.9% | +16.1% | +19.8% |  | +29.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +45.4% | +88.2% | +24.0% | +36.6% |  | +48.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +69.8% | +123.1% | +33.3% | +55.1% |  | +70.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +31.0% | +61.4% | +16.2% | +26.2% |  | +33.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +36.4% | +76.2% | +23.6% | +24.6% |  | +40.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +31.0% | +58.9% | +18.0% | +26.2% |  | +33.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +35.6% | +75.4% | +16.3% | +30.9% |  | +39.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +100.8% | +149.6% | +18.3% | +74.7% |  | +85.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +74.5% | +113.7% | +20.6% | +55.4% |  | +66.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +73.5% | +111.9% | +18.1% | +48.6% |  | +63.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +64.4% | +87.4% | +21.6% | +45.7% |  | +54.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +67.7% | +98.7% | +21.6% | +51.6% |  | +59.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +99.6% | +137.5% | +21.6% | +68.6% |  | +81.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +70.8% | +109.9% | +21.6% | +58.0% |  | +65.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +103.2% | +150.3% | +21.6% | +75.5% |  | +87.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +104.5% | +156.6% | +21.6% | +76.5% |  | +89.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +67.3% | +111.6% | +21.6% | +48.3% |  | +62.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +97.2% | +143.4% | +21.6% | +61.9% |  | +81.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +99.2% | +157.9% | +21.6% | +65.0% |  | +85.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +102.5% | +162.9% | +21.6% | +68.3% |  | +88.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +59.8% | +96.0% | +25.9% | +46.5% |  | +57.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +100.8% | +149.6% | +25.9% | +74.7% |  | +87.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +100.8% | +149.6% | +21.6% | +74.7% |  | +86.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +59.8% | +96.0% | +18.3% | +46.5% |  | +55.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +59.8% | +96.0% | +41.9% | +46.5% |  | +61.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +59.8% | +96.0% | +14.9% | +46.5% |  | +54.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +59.8% | +96.0% | +18.3% | +46.5% |  | +55.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +59.8% | +96.0% | +40.0% | +46.5% |  | +60.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +59.8% | +96.0% | +22.5% | +46.5% |  | +56.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +100.8% | +149.6% | +22.5% | +74.7% |  | +86.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +100.8% | +149.6% | +46.8% | +74.7% |  | +93.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +100.8% | +149.6% | +21.3% | +74.7% |  | +86.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +100.8% | +149.6% | +22.5% | +74.7% |  | +86.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +100.8% | +149.6% | +44.8% | +74.7% |  | +92.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +63.7% | +111.7% | +44.6% | +74.7% |  | +73.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +73.0% | +132.8% | +44.8% | +74.7% |  | +81.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +81.9% | +140.8% | +44.8% | +74.7% |  | +85.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +89.9% | +146.8% | +44.8% | +74.7% |  | +89.1% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +57.7% | +98.9% | +19.3% | +59.7% |  | +58.9% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +57.7% | +95.6% | +21.0% | +56.8% |  | +57.8% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +67.5% | +123.3% | +31.9% | +66.5% |  | +72.3% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +95.8% | +151.9% | +37.8% | +86.1% |  | +92.9% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +53.5% | +104.5% | +16.3% | +58.3% |  | +58.1% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +53.2% | +102.2% | +17.0% | +55.8% |  | +57.0% |
| G15.Q75.G67 | month-end | drift | storm | +66.2% | +114.8% | +17.8% | +56.0% |  | +63.7% |
| G15.Q75.G67 | month-end | monthly EW | storm | +66.3% | +109.2% | +19.2% | +52.8% |  | +61.9% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +44.8% | +81.1% | +15.9% | +38.8% |  | +45.1% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +25.6% | +56.3% | +12.6% | +25.8% |  | +30.1% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +48.3% | +93.4% | +22.5% | +43.1% |  | +51.8% |
| G15.Q75.G67 | month-end | monthly EW | none | +74.2% | +137.8% | +30.4% | +62.3% |  | +76.2% |
| G6.Q75.G67 | daily | drift | storm | +66.4% | +141.0% | +22.1% | +41.3% |  | +67.7% |
| G6.Q75.G67 | daily | monthly EW | storm | +69.5% | +133.6% | +22.7% | +40.4% |  | +66.5% |
| G6.Q75.G67 | daily, 3-day confirmation | drift | storm | +61.5% | +154.8% | +20.9% | +40.8% |  | +69.5% |
| G6.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +64.0% | +149.0% | +20.1% | +40.1% |  | +68.3% |
| G6.Q75.G67 | daily, 5-day confirmation | drift | storm | +58.3% | +151.8% | +26.0% | +38.3% |  | +68.6% |
| G6.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +60.7% | +143.8% | +26.5% | +38.0% |  | +67.3% |
| G6.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +58.2% | +140.4% | +27.3% | +37.3% |  | +65.8% |
| G6.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +39.8% | +115.1% | +24.3% | +24.8% |  | +51.0% |
| G6.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +21.1% | +89.3% | +22.1% | +12.6% |  | +36.2% |
| G6.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +44.5% | +129.8% | +32.1% | +28.5% |  | +58.7% |
| G6.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +71.4% | +177.2% | +39.3% | +46.1% |  | +83.5% |
| G6.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +61.0% | +136.6% | +24.6% | +46.8% |  | +67.2% |
| G6.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +62.4% | +128.6% | +26.3% | +45.5% |  | +65.7% |
| G6.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +53.4% | +157.5% | +6.7% | +54.7% |  | +68.1% |
| G6.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +56.3% | +153.1% | +6.4% | +55.3% |  | +67.8% |
| G6.Q75.G67 | month-end | drift | storm | +68.6% | +156.4% | +24.5% | +45.7% |  | +73.8% |
| G6.Q75.G67 | month-end | monthly EW | storm | +71.2% | +144.8% | +25.8% | +43.0% |  | +71.2% |
| G6.Q75.G67 | month-end | monthly EW | storm + trend half | +47.4% | +107.4% | +23.8% | +30.2% |  | +52.2% |
| G6.Q75.G67 | month-end | monthly EW | storm + trend out | +26.5% | +75.0% | +21.7% | +18.3% |  | +35.4% |
| G6.Q75.G67 | month-end | monthly EW | trend half | +51.7% | +119.3% | +32.3% | +34.1% |  | +59.4% |
| G6.Q75.G67 | month-end | monthly EW | none | +80.9% | +172.7% | +38.4% | +51.6% |  | +85.9% |
| G6.U75.G67 | daily | drift | storm | +53.1% | +167.2% | +36.5% | +44.4% |  | +75.3% |
| G6.U75.G67 | daily | monthly EW | storm | +53.6% | +161.9% | +37.2% | +44.0% |  | +74.2% |
| G6.U75.G67 | daily, 3-day confirmation | drift | storm | +16.0% | +185.8% | +32.0% | +40.4% |  | +68.5% |
| G6.U75.G67 | daily, 3-day confirmation | monthly EW | storm | +16.4% | +178.5% | +29.9% | +39.7% |  | +66.1% |
| G6.U75.G67 | daily, 5-day confirmation | drift | storm | +51.7% | +181.0% | +36.7% | +39.9% |  | +77.3% |
| G6.U75.G67 | daily, 5-day confirmation | monthly EW | storm | +53.7% | +175.3% | +36.8% | +40.1% |  | +76.4% |
| G6.U75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +56.3% | +165.4% | +38.9% | +39.1% |  | +74.9% |
| G6.U75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +34.9% | +135.0% | +34.1% | +27.6% |  | +57.9% |
| G6.U75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +18.1% | +99.8% | +31.3% | +15.9% |  | +41.3% |
| G6.U75.G67 | daily, 5-day confirmation | monthly EW | trend half | +38.9% | +147.1% | +46.0% | +30.7% |  | +65.7% |
| G6.U75.G67 | daily, 5-day confirmation | monthly EW | none | +62.3% | +203.0% | +55.9% | +46.9% |  | +92.0% |
| G6.U75.G67 | daily, 5-day confirmation, list join | drift | storm | +55.5% | +143.4% | +40.0% | +49.3% |  | +72.1% |
| G6.U75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +56.9% | +137.0% | +42.0% | +47.9% |  | +71.0% |
| G6.U75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +44.0% | +174.1% | +20.3% | +47.0% |  | +71.4% |
| G6.U75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +45.0% | +170.3% | +19.4% | +46.4% |  | +70.3% |
| G6.U75.G67 | month-end | drift | storm | +66.3% | +160.9% | +40.3% | +46.4% |  | +78.5% |
| G6.U75.G67 | month-end | monthly EW | storm | +67.0% | +150.8% | +42.7% | +43.2% |  | +75.9% |
| G6.U75.G67 | month-end | monthly EW | storm + trend half | +46.0% | +110.0% | +40.8% | +30.7% |  | +56.9% |
| G6.U75.G67 | month-end | monthly EW | storm + trend out | +27.2% | +75.0% | +38.8% | +19.1% |  | +40.0% |
| G6.U75.G67 | month-end | monthly EW | trend half | +49.9% | +123.0% | +54.0% | +34.7% |  | +65.4% |
| G6.U75.G67 | month-end | monthly EW | none | +75.6% | +181.7% | +59.8% | +51.8% |  | +92.2% |
| G6.U100.G67 | daily | drift | storm | +61.2% | +164.2% | +30.7% | +41.2% |  | +74.3% |
| G6.U100.G67 | daily | monthly EW | storm | +61.7% | +158.5% | +31.6% | +41.8% |  | +73.4% |
| G6.U100.G67 | daily, 3-day confirmation | drift | storm | +49.1% | +184.3% | +24.7% | +39.1% |  | +74.3% |
| G6.U100.G67 | daily, 3-day confirmation | monthly EW | storm | +49.0% | +180.5% | +23.6% | +39.5% |  | +73.2% |
| G6.U100.G67 | daily, 5-day confirmation | drift | storm | +63.6% | +167.2% | +31.6% | +37.5% |  | +74.9% |
| G6.U100.G67 | daily, 5-day confirmation | monthly EW | storm | +65.9% | +160.4% | +31.8% | +38.3% |  | +74.1% |
| G6.U100.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +65.2% | +149.0% | +33.4% | +38.1% |  | +71.4% |
| G6.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +45.7% | +119.1% | +28.4% | +26.2% |  | +54.8% |
| G6.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +27.5% | +83.4% | +24.9% | +14.8% |  | +37.7% |
| G6.U100.G67 | daily, 5-day confirmation | monthly EW | trend half | +50.0% | +128.8% | +36.5% | +30.0% |  | +61.3% |
| G6.U100.G67 | daily, 5-day confirmation | monthly EW | none | +75.3% | +182.9% | +45.4% | +46.7% |  | +87.6% |
| G6.U100.G67 | daily, 5-day confirmation, list join | drift | storm | +63.5% | +140.3% | +34.8% | +43.1% |  | +70.4% |
| G6.U100.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +64.7% | +133.4% | +36.8% | +42.2% |  | +69.3% |
| G6.U100.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +56.3% | +164.1% | +13.8% | +42.4% |  | +69.2% |
| G6.U100.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +56.7% | +160.9% | +13.7% | +42.6% |  | +68.5% |
| G6.U100.G67 | month-end | drift | storm | +64.8% | +145.9% | +34.6% | +40.2% |  | +71.4% |
| G6.U100.G67 | month-end | monthly EW | storm | +65.2% | +134.7% | +36.8% | +37.9% |  | +68.6% |
| G6.U100.G67 | month-end | monthly EW | storm + trend half | +44.7% | +98.5% | +33.0% | +26.7% |  | +50.7% |
| G6.U100.G67 | month-end | monthly EW | storm + trend out | +26.3% | +67.2% | +29.1% | +16.2% |  | +34.7% |
| G6.U100.G67 | month-end | monthly EW | trend half | +48.5% | +109.6% | +42.6% | +30.4% |  | +57.8% |
| G6.U100.G67 | month-end | monthly EW | none | +73.7% | +160.5% | +49.9% | +46.0% |  | +82.5% |
| G8.U75.G67 | daily | drift | storm | +50.8% | +146.6% | +37.7% | +44.7% |  | +69.9% |
| G8.U75.G67 | daily | monthly EW | storm | +52.0% | +142.0% | +38.1% | +44.5% |  | +69.2% |
| G8.U75.G67 | daily, 3-day confirmation | drift | storm | +13.7% | +164.8% | +29.6% | +37.9% |  | +61.5% |
| G8.U75.G67 | daily, 3-day confirmation | monthly EW | storm | +14.3% | +161.5% | +28.1% | +37.9% |  | +60.4% |
| G8.U75.G67 | daily, 5-day confirmation | drift | storm | +43.0% | +154.4% | +33.0% | +39.7% |  | +67.5% |
| G8.U75.G67 | daily, 5-day confirmation | monthly EW | storm | +44.9% | +150.8% | +32.9% | +40.4% |  | +67.2% |
| G8.U75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +47.8% | +139.0% | +33.5% | +39.8% |  | +65.0% |
| G8.U75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +26.5% | +116.7% | +29.7% | +27.4% |  | +50.1% |
| G8.U75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +9.9% | +86.4% | +26.5% | +15.2% |  | +34.5% |
| G8.U75.G67 | daily, 5-day confirmation | monthly EW | trend half | +30.6% | +129.1% | +34.1% | +30.9% |  | +56.2% |
| G8.U75.G67 | daily, 5-day confirmation | monthly EW | none | +54.0% | +179.0% | +44.7% | +48.0% |  | +81.5% |
| G8.U75.G67 | daily, 5-day confirmation, list join | drift | storm | +49.0% | +131.5% | +37.3% | +49.8% |  | +66.9% |
| G8.U75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +50.5% | +126.2% | +38.6% | +49.2% |  | +66.1% |
| G8.U75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +43.9% | +168.4% | +23.2% | +43.0% |  | +69.6% |
| G8.U75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +44.5% | +167.0% | +22.7% | +42.5% |  | +69.2% |
| G8.U75.G67 | month-end | drift | storm | +65.1% | +144.4% | +36.9% | +45.4% |  | +72.9% |
| G8.U75.G67 | month-end | monthly EW | storm | +66.1% | +135.0% | +38.0% | +43.5% |  | +70.7% |
| G8.U75.G67 | month-end | monthly EW | storm + trend half | +44.5% | +99.7% | +34.7% | +31.0% |  | +52.4% |
| G8.U75.G67 | month-end | monthly EW | storm + trend out | +25.1% | +68.9% | +31.4% | +19.3% |  | +36.2% |
| G8.U75.G67 | month-end | monthly EW | trend half | +48.4% | +114.2% | +42.7% | +35.2% |  | +60.1% |
| G8.U75.G67 | month-end | monthly EW | none | +74.9% | +169.2% | +48.9% | +52.8% |  | +86.5% |
| G5.U75.G67 | daily | drift | storm | +50.9% | +189.4% | +33.9% | +47.1% |  | +80.4% |
| G5.U75.G67 | daily | monthly EW | storm | +51.5% | +185.7% | +34.4% | +46.6% |  | +79.6% |
| G5.U75.G67 | daily, 3-day confirmation | drift | storm | +15.1% | +220.7% | +34.8% | +45.5% |  | +79.0% |
| G5.U75.G67 | daily, 3-day confirmation | monthly EW | storm | +15.2% | +216.1% | +33.0% | +44.6% |  | +77.2% |
| G5.U75.G67 | daily, 5-day confirmation | drift | storm | +48.3% | +210.1% | +42.1% | +43.8% |  | +86.1% |
| G5.U75.G67 | daily, 5-day confirmation | monthly EW | storm | +49.7% | +206.5% | +42.2% | +43.8% |  | +85.5% |
| G5.U75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +50.8% | +192.8% | +43.1% | +43.6% |  | +82.6% |
| G5.U75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +31.2% | +152.1% | +39.1% | +31.5% |  | +63.5% |
| G5.U75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +14.7% | +106.2% | +35.9% | +19.8% |  | +44.2% |
| G5.U75.G67 | daily, 5-day confirmation | monthly EW | trend half | +34.8% | +165.1% | +51.6% | +34.4% |  | +71.5% |
| G5.U75.G67 | daily, 5-day confirmation | monthly EW | none | +57.5% | +237.3% | +62.3% | +50.1% |  | +101.8% |
| G5.U75.G67 | daily, 5-day confirmation, list join | drift | storm | +53.0% | +158.9% | +39.2% | +50.4% |  | +75.4% |
| G5.U75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +54.8% | +154.2% | +41.4% | +49.4% |  | +75.0% |
| G5.U75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +48.9% | +197.8% | +22.9% | +46.0% |  | +78.9% |
| G5.U75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +50.2% | +195.6% | +21.6% | +45.2% |  | +78.1% |
| G5.U75.G67 | month-end | drift | storm | +65.2% | +167.9% | +38.4% | +49.1% |  | +80.2% |
| G5.U75.G67 | month-end | monthly EW | storm | +66.1% | +156.9% | +40.5% | +47.2% |  | +77.7% |
| G5.U75.G67 | month-end | monthly EW | storm + trend half | +45.1% | +114.0% | +38.5% | +34.5% |  | +58.0% |
| G5.U75.G67 | month-end | monthly EW | storm + trend out | +26.3% | +77.5% | +36.4% | +22.6% |  | +40.7% |
| G5.U75.G67 | month-end | monthly EW | trend half | +49.1% | +127.3% | +51.4% | +38.7% |  | +66.6% |
| G5.U75.G67 | month-end | monthly EW | none | +74.9% | +188.5% | +57.4% | +56.4% |  | +94.3% |
| G4.G67 | daily | drift | storm | +63.9% | +169.1% | +26.3% | +38.2% |  | +74.4% |
| G4.G67 | daily | monthly EW | storm | +67.2% | +164.5% | +26.4% | +38.0% |  | +74.0% |
| G4.G67 | daily, 3-day confirmation | drift | storm | +63.0% | +210.9% | +26.7% | +42.2% |  | +85.7% |
| G4.G67 | daily, 3-day confirmation | monthly EW | storm | +65.0% | +208.1% | +25.2% | +41.2% |  | +84.9% |
| G4.G67 | daily, 5-day confirmation | drift | storm | +63.7% | +184.7% | +31.8% | +42.0% |  | +80.5% |
| G4.G67 | daily, 5-day confirmation | monthly EW | storm | +66.0% | +176.9% | +31.6% | +42.2% |  | +79.2% |
| G4.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +65.1% | +167.6% | +32.1% | +42.6% |  | +76.9% |
| G4.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +48.2% | +129.7% | +28.0% | +29.9% |  | +59.0% |
| G4.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +31.8% | +89.5% | +24.5% | +18.3% |  | +41.0% |
| G4.G67 | daily, 5-day confirmation | monthly EW | trend half | +51.8% | +141.8% | +33.6% | +33.5% |  | +65.2% |
| G4.G67 | daily, 5-day confirmation | monthly EW | none | +73.7% | +205.6% | +41.5% | +50.1% |  | +92.7% |
| G4.G67 | daily, 5-day confirmation, list join | drift | storm | +61.8% | +155.6% | +28.7% | +45.4% |  | +72.9% |
| G4.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +63.9% | +150.3% | +30.0% | +45.3% |  | +72.4% |
| G4.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +73.2% | +187.3% | +16.8% | +34.0% |  | +77.8% |
| G4.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +75.7% | +186.1% | +16.0% | +33.8% |  | +77.9% |
| G4.G67 | month-end | drift | storm | +74.7% | +143.3% | +30.4% | +46.4% |  | +73.7% |
| G4.G67 | month-end | monthly EW | storm | +77.5% | +134.4% | +31.9% | +46.6% |  | +72.6% |
| G4.G67 | month-end | monthly EW | storm + trend half | +55.3% | +97.2% | +28.4% | +34.7% |  | +53.9% |
| G4.G67 | month-end | monthly EW | storm + trend out | +35.4% | +65.2% | +25.0% | +23.4% |  | +37.2% |
| G4.G67 | month-end | monthly EW | trend half | +59.9% | +108.2% | +36.0% | +38.7% |  | +60.7% |
| G4.G67 | month-end | monthly EW | none | +87.7% | +159.9% | +41.4% | +55.5% |  | +86.1% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm [executed one close later] | -27.2% | -20.6% | -24.3% | -24.6% | -21.0% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -27.8% | -21.4% | -21.2% | -20.7% | -19.4% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -28.1% | -21.3% | -20.8% | -20.9% | -19.4% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -24.2% | -21.5% | -21.7% | -21.9% | -21.4% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -25.6% | -21.5% | -23.2% | -23.1% | -23.9% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -27.3% | -21.9% | -24.8% | -22.9% | -27.9% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -28.6% | -21.9% | -24.3% | -22.8% | -22.3% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -28.3% | -21.6% | -24.3% | -23.2% | -22.3% |
| G15.Q75.G67 | storm + trend half | -27.6% | -16.5% | -22.9% | -19.0% | -19.8% |
| G15.Q75.G67 | storm + trend out | -28.7% | -11.5% | -22.9% | -15.5% | -17.7% |
| G15.Q75.G67 | trend half | -29.5% | -23.3% | -30.9% | -19.9% | -19.8% |
| G15.Q75.G67 | none | -30.9% | -34.1% | -38.4% | -24.2% | -21.8% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -20.9% | -13.2% | -21.8% | -15.7% | -15.3% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -22.2% | -15.9% | -22.9% | -17.9% | -19.2% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -20.9% | -13.2% | -27.7% | -15.7% | -15.3% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -25.6% | -18.9% | -18.0% | -17.9% | -14.9% |
| G15.Q75.G67 | storm, V-shape 2x all | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm + V 1x all | -27.1% | -21.0% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm + V 2x top-quartile | -27.1% | -21.0% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm + V 2x all | -27.1% | -21.3% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm + V 3x top-quartile | -27.1% | -21.0% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -27.1% | -21.3% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm + V stop-sized all | -27.1% | -21.3% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm + V 2x all, index exit | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm, 2x in V windows | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G6.Q75.G67 | storm | -25.0% | -23.5% | -23.4% | -23.8% | -24.4% |
| G6.Q75.G67 | storm [executed one close later] | -27.4% | -21.9% | -24.1% | -25.7% | -22.9% |
| G6.Q75.G67 | storm + trend half | -27.5% | -18.7% | -23.4% | -20.1% | -21.8% |
| G6.Q75.G67 | storm + trend out | -30.7% | -13.7% | -23.4% | -16.4% | -19.5% |
| G6.Q75.G67 | trend half | -28.8% | -24.5% | -33.8% | -21.0% | -21.8% |
| G6.Q75.G67 | none | -27.6% | -34.6% | -43.3% | -25.5% | -24.4% |
| G6.U75.G67 | storm | -22.4% | -20.5% | -24.8% | -21.7% | -24.3% |
| G6.U75.G67 | storm [executed one close later] | -23.6% | -18.8% | -25.2% | -24.0% | -22.9% |
| G6.U75.G67 | storm + trend half | -26.8% | -17.3% | -24.8% | -17.9% | -21.6% |
| G6.U75.G67 | storm + trend out | -31.7% | -14.2% | -24.8% | -14.0% | -20.8% |
| G6.U75.G67 | trend half | -27.9% | -23.7% | -32.3% | -18.9% | -21.6% |
| G6.U75.G67 | none | -24.8% | -32.7% | -42.8% | -23.8% | -24.3% |
| G6.U100.G67 | storm | -22.4% | -21.8% | -23.2% | -20.6% | -24.5% |
| G6.U100.G67 | storm [executed one close later] | -23.6% | -20.0% | -23.5% | -22.6% | -23.1% |
| G6.U100.G67 | storm + trend half | -26.8% | -17.9% | -23.2% | -17.2% | -21.8% |
| G6.U100.G67 | storm + trend out | -31.7% | -14.0% | -23.2% | -13.7% | -19.5% |
| G6.U100.G67 | trend half | -27.9% | -22.8% | -33.6% | -18.1% | -21.8% |
| G6.U100.G67 | none | -24.8% | -31.2% | -43.2% | -22.5% | -24.5% |
| G8.U75.G67 | storm | -24.2% | -21.8% | -23.0% | -22.0% | -22.7% |
| G8.U75.G67 | storm [executed one close later] | -25.4% | -20.1% | -24.9% | -24.1% | -21.5% |
| G8.U75.G67 | storm + trend half | -27.5% | -18.6% | -23.0% | -18.3% | -20.5% |
| G8.U75.G67 | storm + trend out | -31.6% | -15.5% | -23.0% | -14.7% | -18.5% |
| G8.U75.G67 | trend half | -28.8% | -24.8% | -28.6% | -19.3% | -20.5% |
| G8.U75.G67 | none | -26.8% | -33.6% | -31.3% | -23.8% | -22.7% |
| G5.U75.G67 | storm | -26.2% | -21.1% | -25.6% | -22.0% | -25.2% |
| G5.U75.G67 | storm [executed one close later] | -25.9% | -19.3% | -26.0% | -23.9% | -23.7% |
| G5.U75.G67 | storm + trend half | -29.2% | -17.7% | -25.6% | -17.3% | -22.5% |
| G5.U75.G67 | storm + trend out | -33.0% | -14.5% | -25.6% | -12.6% | -22.1% |
| G5.U75.G67 | trend half | -30.1% | -24.3% | -33.1% | -18.6% | -22.5% |
| G5.U75.G67 | none | -28.3% | -33.6% | -43.4% | -24.4% | -25.2% |
| G4.G67 | storm | -26.3% | -25.1% | -29.4% | -22.5% | -23.7% |
| G4.G67 | storm [executed one close later] | -26.8% | -23.8% | -30.7% | -24.0% | -22.0% |
| G4.G67 | storm + trend half | -30.5% | -19.8% | -29.4% | -18.6% | -21.0% |
| G4.G67 | storm + trend out | -35.5% | -14.5% | -29.4% | -14.6% | -20.6% |
| G4.G67 | trend half | -31.5% | -25.5% | -36.5% | -19.4% | -21.0% |
| G4.G67 | none | -28.5% | -35.8% | -46.3% | -24.1% | -23.7% |
| exposure: storm (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.4% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 59; median capture 27%, median share of time held 38%, median round trips 5, median re-buy price vs the previous exit +26.2% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 4 | 20% | +14479% | +219% | 23% | -76% | -8% | +118% | +13% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 5 | 27% | +6125% | +56% | 11% | -48% | -16% | +67% | +35% |
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 6 | 53% | +4705% | +828% | 58% | -30% | +5% | +227% | +16% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 11 | 33% | +3999% | +20% | 5% | -59% | -27% | +45% | +16% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 6 | 35% | +3634% | +145% | 25% | -66% | -15% | +120% | +53% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 4 | 49% | +2985% | +523% | 53% | -46% | -9% | +240% | +27% |
| 6857.T | 2019-04-24 → 2026-11-18 | 7.6 | 4 | 36% | +2374% | +331% | 46% | -55% | -9% | +120% | +86% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 36% | +2351% | +14% | 4% | -69% | -27% | +37% | +14% |
| TDG | 2012-08-22 → 2025-08-21 | 13.0 | 4 | 30% | +2128% | +92% | 21% | -63% | -13% | +127% | +28% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 2 | 15% | +2059% | -11% | -4% | -73% | -34% | +34% | +2335% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 7% | +1825% | -11% | -4% | -61% | -5% | -0% | +54% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 48% | +1819% | +98% | 23% | -77% | -15% | +71% | +22% |
| HEI | 2012-12-12 → 2026-03-10 | 13.2 | 5 | 14% | +1779% | +6% | 2% | -58% | -13% | +23% | +54% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 57% | +1578% | +245% | 44% | -51% | -14% | +112% | +12% |
| SHOP.TO | 2017-08-25 → 2026-12-31 | 9.3 | 9 | 31% | +1550% | +0% | 0% | -85% | -23% | +22% | +21% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 33% | +1506% | +90% | 23% | -33% | -7% | +76% | +9% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 49% | +1456% | +179% | 37% | -48% | -23% | +105% | +26% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 54% | +1437% | +1249% | 95% | -64% | -10% | +753% | -0% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| URI | 2012-12-24 → 2024-06-17 | 11.5 | 6 | 24% | +1303% | +81% | 22% | -64% | -10% | +55% | +17% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 11 | 42% | +1265% | +104% | 27% | -53% | -11% | +59% | +20% |
| DPLM.L | 2012-02-01 → 2026-11-19 | 14.8 | 14 | 44% | +1252% | +23% | 8% | -48% | -19% | +25% | +16% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 7 | 43% | +1184% | +114% | 30% | -34% | -13% | +97% | +18% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 19% | +1130% | +16% | 6% | -56% | -4% | +14% | +237% |
| NIBE-B.ST | 2012-09-18 → 2023-05-26 | 10.7 | 2 | 3% | +1005% | -22% | -10% | -56% | -16% | -6% | +1309% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 65; median capture 31%, median share of time held 43%, median round trips 7, median re-buy price vs the previous exit +20.9% (100% of re-entries above the exit price), median worst stock drawdown in the span -51% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 5 | 21% | +14479% | +245% | 25% | -76% | -8% | +118% | +31% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 5 | 27% | +6125% | +56% | 11% | -48% | -16% | +67% | +35% |
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 10 | 74% | +4705% | +1333% | 69% | -30% | -19% | +227% | +13% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 13 | 35% | +3999% | -9% | -3% | -59% | -27% | +45% | +16% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 7 | 42% | +3634% | +194% | 30% | -66% | -15% | +120% | +30% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 5 | 57% | +2985% | +723% | 61% | -46% | -9% | +240% | +24% |
| PANW | 2014-02-07 → 2026-11-12 | 12.8 | 12 | 47% | +2844% | +98% | 20% | -48% | -23% | +105% | +25% |
| 6857.T | 2019-04-24 → 2026-11-18 | 7.6 | 4 | 36% | +2374% | +331% | 46% | -55% | -9% | +120% | +86% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 16 | 41% | +2351% | +29% | 8% | -69% | -27% | +37% | +14% |
| MPWR | 2015-11-03 → 2026-07-22 | 10.7 | 9 | 63% | +2341% | +432% | 52% | -52% | -19% | +122% | +21% |
| TDG | 2012-08-22 → 2025-08-21 | 13.0 | 7 | 49% | +2128% | +143% | 29% | -63% | -13% | +127% | +30% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 2 | 15% | +2059% | -11% | -4% | -73% | -34% | +34% | +2335% |
| HEI | 2012-12-12 → 2026-12-31 | 14.1 | 10 | 46% | +1952% | +294% | 45% | -58% | -14% | +147% | +15% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 7% | +1825% | -11% | -4% | -61% | -5% | -0% | +54% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 48% | +1819% | +98% | 23% | -77% | -15% | +71% | +22% |
| KLAC | 2017-12-22 → 2026-07-30 | 8.6 | 11 | 58% | +1771% | +154% | 32% | -44% | -15% | +109% | +18% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 57% | +1578% | +245% | 44% | -51% | -14% | +112% | +12% |
| ASML.AS | 2012-02-14 → 2024-07-30 | 12.5 | 7 | 35% | +1577% | +128% | 29% | -56% | -4% | +116% | +26% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 8 | 32% | +1555% | +201% | 39% | -64% | -10% | +63% | +17% |
| SHOP.TO | 2017-08-25 → 2026-12-31 | 9.3 | 9 | 32% | +1550% | +3% | 1% | -85% | -23% | +22% | +21% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 5 | 36% | +1506% | +70% | 19% | -33% | -11% | +76% | +13% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 54% | +1437% | +1249% | 95% | -64% | -10% | +753% | -0% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 14 | 52% | +1265% | +133% | 32% | -53% | -11% | +59% | +18% |
| DPLM.L | 2012-02-01 → 2026-11-19 | 14.8 | 16 | 53% | +1252% | +36% | 12% | -48% | -19% | +25% | +16% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 7 | 43% | +1184% | +114% | 30% | -34% | -13% | +97% | +18% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 69; median capture 46%, median share of time held 52%, median round trips 3, median re-buy price vs the previous exit +54.7% (100% of re-entries above the exit price), median worst stock drawdown in the span -53% vs median worst trade -11%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 5 | 45% | +14479% | +2990% | 69% | -76% | -8% | +770% | +30% |
| AVGO | 2014-10-20 → 2026-12-31 | 12.2 | 2 | 46% | +6530% | +619% | 47% | -48% | +129% | +214% | +822% |
| 2382.HK | 2012-03-02 → 2022-03-31 | 10.1 | 3 | 78% | +5239% | +1516% | 70% | -64% | -44% | +773% | +90% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 64% | +4069% | +1113% | 67% | -52% | -27% | +574% | +100% |
| AXON | 2013-08-20 → 2026-05-29 | 12.8 | 7 | 63% | +4028% | +100% | 19% | -60% | -48% | +114% | +60% |
| NVDA | 2017-05-16 → 2026-12-31 | 9.6 | 3 | 72% | +3894% | +245% | 34% | -66% | -2% | +210% | +243% |
| CSU.TO | 2012-01-24 → 2025-10-31 | 13.8 | 4 | 81% | +3464% | +1807% | 83% | -34% | +8% | +819% | +28% |
| NVMI.TA | 2016-05-11 → 2026-12-31 | 10.6 | 3 | 64% | +2405% | +117% | 24% | -54% | -9% | +139% | +241% |
| 6857.T | 2019-04-24 → 2026-12-31 | 7.7 | 3 | 64% | +2326% | +776% | 68% | -55% | +44% | +178% | +88% |
| SMCI | 2014-06-11 → 2025-10-29 | 11.4 | 3 | 41% | +2226% | +389% | 50% | -85% | +10% | +158% | +150% |
| TDG | 2012-08-22 → 2025-11-28 | 13.3 | 3 | 51% | +2225% | +149% | 29% | -63% | -11% | +157% | +208% |
| MELI | 2012-03-23 → 2025-11-28 | 13.7 | 10 | 67% | +2089% | +297% | 45% | -69% | -23% | +325% | +14% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 2 | 63% | +1997% | +621% | 65% | -53% | -9% | +694% | +191% |
| LOTB.BR | 2013-08-20 → 2026-12-31 | 13.4 | 4 | 48% | +1944% | +331% | 48% | -38% | +37% | +66% | +63% |
| ODFL | 2012-10-19 → 2023-12-12 | 11.1 | 2 | 36% | +1840% | +157% | 32% | -38% | +23% | +110% | +654% |
| URI | 2012-12-24 → 2026-02-27 | 13.2 | 3 | 47% | +1833% | +167% | 33% | -64% | -10% | +122% | +170% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 9 | 59% | +1819% | +230% | 40% | -77% | -15% | +153% | +16% |
| PANW | 2014-02-07 → 2025-11-26 | 11.8 | 7 | 76% | +1591% | +387% | 56% | -48% | -23% | +204% | +26% |
| HEI | 2012-12-12 → 2026-03-31 | 13.3 | 6 | 34% | +1582% | +56% | 16% | -58% | -22% | +65% | +83% |
| SHOP.TO | 2017-08-25 → 2026-12-31 | 9.3 | 3 | 72% | +1550% | +348% | 53% | -85% | -8% | +234% | +115% |
| FTAI | 2019-11-05 → 2026-11-30 | 7.1 | 2 | 32% | +1523% | -28% | -12% | -73% | -34% | +9% | +2151% |
| NOW | 2014-01-14 → 2025-10-31 | 11.8 | 6 | 76% | +1495% | +576% | 69% | -51% | -14% | +502% | +14% |
| TSLA | 2014-02-13 → 2023-02-28 | 9.0 | 3 | 45% | +1446% | -20% | -8% | -74% | -12% | -4% | +521% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 3 | 86% | +1437% | +855% | 83% | -64% | -10% | +996% | +30% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 93% | +1331% | +650% | 76% | -48% | -14% | +663% | +39% |
| DPLM.L | 2012-02-01 → 2026-12-31 | 14.9 | 13 | 48% | +1310% | +27% | 9% | -48% | -24% | +47% | +17% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 70% | +1303% | +567% | 72% | -58% | -16% | +173% | +22% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 8 | 50% | +1265% | +250% | 48% | -53% | -7% | +134% | +18% |
| MPWR | 2014-12-09 → 2025-02-28 | 10.2 | 4 | 67% | +1250% | +38% | 12% | -46% | -31% | +164% | +93% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 2 | 75% | +1184% | +523% | 72% | -34% | +34% | +365% | +106% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 64; median capture 44%, median share of time held 51%, median round trips 4, median re-buy price vs the previous exit +43.3% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -11%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 4 | 27% | +14479% | +343% | 30% | -76% | -8% | +203% | +64% |
| AVGO | 2014-10-20 → 2026-12-31 | 12.2 | 2 | 42% | +6530% | +380% | 37% | -48% | +53% | +214% | +1282% |
| 2382.HK | 2012-03-02 → 2022-03-31 | 10.1 | 3 | 78% | +5239% | +1516% | 70% | -64% | -44% | +773% | +90% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 63% | +4069% | +937% | 63% | -52% | -27% | +406% | +25% |
| CSU.TO | 2012-01-24 → 2025-10-31 | 13.8 | 4 | 81% | +3464% | +1807% | 83% | -34% | +8% | +819% | +28% |
| NVDA | 2017-12-27 → 2026-12-31 | 9.0 | 3 | 65% | +2664% | +133% | 26% | -66% | -21% | +179% | +250% |
| AXON | 2014-01-14 → 2026-05-29 | 12.4 | 8 | 56% | +2383% | -38% | -15% | -60% | -48% | +114% | +67% |
| 6857.T | 2019-04-24 → 2026-12-31 | 7.7 | 3 | 38% | +2326% | +373% | 49% | -55% | +44% | +118% | +131% |
| SMCI | 2014-06-11 → 2025-10-29 | 11.4 | 3 | 41% | +2226% | +389% | 50% | -85% | +10% | +158% | +150% |
| TDG | 2012-08-22 → 2025-11-28 | 13.3 | 3 | 39% | +2225% | +119% | 25% | -63% | -9% | +157% | +379% |
| MELI | 2012-03-23 → 2025-11-28 | 13.7 | 10 | 67% | +2089% | +297% | 45% | -69% | -23% | +325% | +14% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 2 | 63% | +1997% | +621% | 65% | -53% | -9% | +694% | +191% |
| ODFL | 2012-10-19 → 2023-12-12 | 11.1 | 2 | 36% | +1840% | +157% | 32% | -38% | +23% | +110% | +654% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 9 | 51% | +1819% | +162% | 33% | -77% | -15% | +153% | +16% |
| HEI | 2012-12-12 → 2026-03-31 | 13.3 | 6 | 24% | +1582% | +3% | 1% | -58% | -22% | +23% | +83% |
| SHOP.TO | 2017-08-25 → 2026-12-31 | 9.3 | 4 | 67% | +1550% | +241% | 44% | -85% | -8% | +114% | +31% |
| FTAI | 2019-11-05 → 2026-11-30 | 7.1 | 2 | 32% | +1523% | -28% | -12% | -73% | -34% | +9% | +2151% |
| URI | 2012-12-24 → 2024-12-31 | 12.0 | 7 | 26% | +1503% | +78% | 21% | -64% | -10% | +55% | +16% |
| NOW | 2014-01-14 → 2025-10-31 | 11.8 | 6 | 76% | +1495% | +576% | 69% | -51% | -14% | +502% | +14% |
| TSLA | 2014-02-13 → 2023-02-28 | 9.0 | 3 | 45% | +1446% | -20% | -8% | -74% | -12% | -4% | +521% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 8 | 61% | +1443% | +280% | 49% | -48% | -23% | +130% | +25% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 71% | +1437% | +517% | 67% | -64% | -10% | +290% | +55% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 93% | +1331% | +650% | 76% | -48% | -14% | +663% | +39% |
| DPLM.L | 2012-02-01 → 2026-12-31 | 14.9 | 13 | 48% | +1310% | +27% | 9% | -48% | -24% | +47% | +17% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 70% | +1303% | +567% | 72% | -58% | -16% | +173% | +22% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 8 | 50% | +1265% | +250% | 48% | -53% | -7% | +134% | +18% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 2 | 75% | +1184% | +523% | 72% | -34% | +34% | +365% | +106% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 5 | 81% | +1153% | +411% | 64% | -47% | -8% | +140% | +27% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 24% | +1130% | -11% | -5% | -56% | -13% | +7% | +237% |
| APO | 2013-06-21 → 2025-03-06 | 11.7 | 5 | 36% | +1112% | +128% | 33% | -57% | -11% | +90% | +48% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 63; median capture 32%, median share of time held 41%, median round trips 5, median re-buy price vs the previous exit +27.7% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 4 | 25% | +14479% | +423% | 33% | -76% | -8% | +257% | +39% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 57% | +9097% | +1129% | 55% | -64% | -11% | +382% | +35% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 3 | 31% | +6125% | +162% | 23% | -48% | -12% | +234% | +853% |
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 5 | 54% | +4705% | +976% | 61% | -30% | +5% | +429% | +49% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 10 | 41% | +3999% | +84% | 16% | -59% | -27% | +45% | +8% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 6 | 47% | +3634% | +48% | 11% | -66% | -27% | +125% | +50% |
| FIX | 2020-10-13 → 2026-08-31 | 5.9 | 3 | 55% | +2715% | +665% | 61% | -46% | -9% | +210% | +109% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 40% | +2351% | +40% | 10% | -69% | -27% | +75% | +14% |
| 6857.T | 2019-04-24 → 2026-12-31 | 7.7 | 4 | 37% | +2326% | +323% | 45% | -55% | -11% | +120% | +86% |
| TDG | 2012-08-22 → 2025-08-21 | 13.0 | 4 | 30% | +2128% | +92% | 21% | -63% | -13% | +127% | +28% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 22% | +2059% | -36% | -14% | -73% | -34% | +34% | +1100% |
| ODFL | 2012-10-19 → 2023-12-12 | 11.1 | 3 | 29% | +1840% | +129% | 28% | -38% | -3% | +136% | +298% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 48% | +1819% | +98% | 23% | -77% | -15% | +71% | +22% |
| HEI | 2012-12-12 → 2026-03-10 | 13.2 | 5 | 14% | +1779% | +6% | 2% | -58% | -13% | +23% | +54% |
| TSLA | 2014-02-13 → 2022-10-31 | 8.7 | 3 | 33% | +1610% | +4% | 1% | -61% | -5% | +13% | +507% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +274% | 47% | -51% | -14% | +128% | +12% |
| XYZ | 2016-12-13 → 2021-10-05 | 4.8 | 3 | 62% | +1577% | +106% | 26% | -62% | -45% | +340% | +274% |
| SHOP.TO | 2017-08-25 → 2026-12-31 | 9.3 | 6 | 50% | +1550% | +827% | 79% | -85% | -23% | +680% | +18% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 34% | +1506% | +84% | 22% | -33% | -7% | +76% | +9% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 51% | +1456% | +199% | 40% | -48% | -23% | +105% | +26% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 59% | +1437% | +712% | 77% | -64% | -10% | +413% | +22% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 84% | +1331% | +340% | 56% | -48% | -14% | +328% | +50% |
| URI | 2012-12-24 → 2024-06-17 | 11.5 | 6 | 24% | +1303% | +81% | 22% | -64% | -10% | +55% | +17% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 9 | 47% | +1303% | +328% | 55% | -58% | -16% | +159% | +20% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 8 | 46% | +1265% | +247% | 48% | -53% | -7% | +133% | +18% |
| DPLM.L | 2012-02-01 → 2026-11-19 | 14.8 | 14 | 45% | +1252% | +18% | 6% | -48% | -19% | +25% | +17% |
| SMCI | 2014-06-11 → 2024-10-31 | 10.4 | 3 | 24% | +1185% | +213% | 45% | -75% | -4% | +158% | +125% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 6 | 46% | +1184% | +142% | 35% | -34% | -13% | +139% | +19% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 59% | +1153% | +329% | 58% | -47% | -10% | +85% | +17% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 63; median capture 32%, median share of time held 41%, median round trips 5, median re-buy price vs the previous exit +30.3% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 4 | 24% | +14479% | +447% | 34% | -76% | -8% | +274% | +32% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 56% | +9097% | +1146% | 56% | -64% | -11% | +389% | +35% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 3 | 31% | +6125% | +162% | 23% | -48% | -12% | +234% | +853% |
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 5 | 54% | +4705% | +976% | 61% | -30% | +5% | +429% | +49% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 10 | 40% | +3999% | +29% | 7% | -59% | -27% | +45% | +8% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 6 | 45% | +3634% | +91% | 18% | -66% | -15% | +125% | +50% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 22% | +3042% | +665% | 59% | -72% | +27% | +158% | +125% |
| FIX | 2020-10-13 → 2026-08-31 | 5.9 | 3 | 55% | +2715% | +665% | 61% | -46% | -9% | +210% | +109% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 40% | +2351% | +40% | 10% | -69% | -27% | +75% | +14% |
| TDG | 2012-08-22 → 2025-08-21 | 13.0 | 4 | 30% | +2128% | +92% | 21% | -63% | -13% | +127% | +28% |
| 6857.T | 2019-04-24 → 2026-11-20 | 7.6 | 4 | 36% | +2104% | +284% | 44% | -55% | -19% | +120% | +86% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| ODFL | 2012-10-19 → 2023-12-12 | 11.1 | 3 | 29% | +1840% | +129% | 28% | -38% | -3% | +136% | +298% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 48% | +1819% | +98% | 23% | -77% | -15% | +71% | +22% |
| HEI | 2012-12-12 → 2026-03-10 | 13.2 | 5 | 14% | +1779% | +6% | 2% | -58% | -13% | +23% | +54% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 29% | +1738% | +12% | 4% | -61% | -5% | +13% | +507% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +274% | 47% | -51% | -14% | +128% | +12% |
| XYZ | 2016-12-13 → 2021-10-05 | 4.8 | 4 | 55% | +1577% | +62% | 17% | -62% | -45% | +317% | +32% |
| SHOP.TO | 2017-08-25 → 2026-12-31 | 9.3 | 6 | 50% | +1550% | +827% | 79% | -85% | -23% | +680% | +18% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 34% | +1506% | +84% | 22% | -33% | -7% | +76% | +9% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 51% | +1456% | +199% | 40% | -48% | -23% | +105% | +26% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 59% | +1437% | +715% | 77% | -64% | -10% | +415% | +22% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 84% | +1331% | +351% | 57% | -48% | -14% | +339% | +50% |
| URI | 2012-12-24 → 2024-06-17 | 11.5 | 6 | 24% | +1303% | +81% | 22% | -64% | -10% | +55% | +17% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 9 | 47% | +1303% | +328% | 55% | -58% | -16% | +159% | +20% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 8 | 46% | +1265% | +247% | 48% | -53% | -7% | +133% | +18% |
| DPLM.L | 2012-02-01 → 2026-11-19 | 14.8 | 14 | 45% | +1252% | +18% | 6% | -48% | -19% | +25% | +17% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 6 | 46% | +1184% | +142% | 35% | -34% | -13% | +139% | +19% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 59% | +1153% | +329% | 58% | -47% | -10% | +85% | +17% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 63; median capture 29%, median share of time held 41%, median round trips 5, median re-buy price vs the previous exit +32.4% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 7 | 38% | +14479% | +1954% | 61% | -76% | -20% | +660% | +23% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 53% | +9097% | +936% | 52% | -64% | -11% | +307% | +35% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 3 | 31% | +6125% | +162% | 23% | -48% | -12% | +234% | +853% |
| NVDA | 2017-05-16 → 2026-11-05 | 9.5 | 6 | 51% | +5296% | +207% | 28% | -66% | -15% | +151% | +50% |
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 5 | 54% | +4705% | +976% | 61% | -30% | +5% | +429% | +49% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 7 | 48% | +4069% | +393% | 43% | -52% | -27% | +191% | +37% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 13 | 36% | +3999% | -21% | -6% | -59% | -27% | +45% | +16% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 22% | +3042% | +665% | 59% | -72% | +27% | +158% | +125% |
| FIX | 2020-10-13 → 2026-08-31 | 5.9 | 3 | 55% | +2715% | +665% | 61% | -46% | -9% | +210% | +109% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 37% | +2351% | +15% | 4% | -69% | -27% | +37% | +14% |
| TDG | 2012-08-22 → 2025-08-21 | 13.0 | 4 | 30% | +2128% | +92% | 21% | -63% | -13% | +127% | +28% |
| 6857.T | 2019-04-24 → 2026-11-20 | 7.6 | 4 | 36% | +2104% | +206% | 36% | -55% | -19% | +120% | +134% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 11 | 50% | +1819% | +84% | 21% | -77% | -15% | +71% | +23% |
| HEI | 2012-12-12 → 2026-03-10 | 13.2 | 5 | 14% | +1779% | +6% | 2% | -58% | -13% | +23% | +54% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 29% | +1738% | +12% | 4% | -61% | -5% | +13% | +507% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 57% | +1578% | +245% | 44% | -51% | -14% | +112% | +12% |
| XYZ | 2016-12-13 → 2021-10-05 | 4.8 | 4 | 55% | +1577% | +62% | 17% | -62% | -45% | +317% | +32% |
| SHOP.TO | 2017-08-25 → 2026-12-31 | 9.3 | 6 | 54% | +1550% | +915% | 83% | -85% | -23% | +884% | +18% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 34% | +1506% | +84% | 22% | -33% | -7% | +76% | +9% |
| ODFL | 2012-10-19 → 2023-05-09 | 10.6 | 2 | 26% | +1479% | +121% | 29% | -38% | -6% | +136% | +613% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 54% | +1456% | +124% | 29% | -48% | -23% | +54% | +28% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 59% | +1437% | +715% | 77% | -64% | -10% | +415% | +22% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 84% | +1331% | +351% | 57% | -48% | -14% | +339% | +50% |
| URI | 2012-12-24 → 2024-06-17 | 11.5 | 4 | 25% | +1303% | +119% | 30% | -64% | -10% | +101% | +67% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 9 | 45% | +1303% | +344% | 56% | -58% | -16% | +143% | +14% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 9 | 45% | +1265% | +236% | 46% | -53% | -11% | +153% | +15% |
| DPLM.L | 2012-02-01 → 2026-11-19 | 14.8 | 14 | 44% | +1252% | +23% | 8% | -48% | -19% | +25% | +16% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 6 | 46% | +1184% | +142% | 35% | -34% | -13% | +139% | +19% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 35, 2013: 52, 2014: 58, 2015: 72, 2016: 71, 2017: 74, 2018: 81, 2019: 77, 2020: 72, 2021: 90, 2022: 98, 2023: 57, 2024: 72, 2025: 83, 2026: 84. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AXON | 2013-07-31 | 2026-04-30 | 91 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| MPWR | 2014-11-28 | 2025-01-31 | 88 | 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| NVDA | 2017-04-28 | 2026-11-30 | 85 | 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026 |
| TDG | 2012-11-30 | 2025-10-31 | 83 | 2012, 2013, 2014, 2015, 2016, 2017, 2019, 2020, 2024, 2025 |
| ANET | 2017-07-31 | 2026-12-31 | 81 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| CSU.TO | 2012-11-30 | 2025-09-30 | 80 | 2012, 2013, 2014, 2015, 2016, 2017, 2020, 2021, 2024, 2025 |
| URI | 2012-11-30 | 2026-01-30 | 77 | 2012, 2013, 2014, 2015, 2018, 2022, 2023, 2024, 2025, 2026 |
| SHOP.TO | 2017-12-29 | 2026-10-30 | 76 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| 2382.HK | 2014-04-30 | 2022-02-28 | 75 | 2014, 2015, 2016, 2017, 2018, 2019, 2021, 2022 |
| MELI | 2017-07-31 | 2025-10-31 | 73 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| LOTB.BR | 2013-06-28 | 2025-04-30 | 72 | 2013, 2015, 2016, 2017, 2021, 2022, 2023, 2024, 2025 |
| AMZN | 2012-11-30 | 2021-06-30 | 72 | 2012, 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| DXCM | 2014-02-28 | 2022-03-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| NFLX | 2014-04-30 | 2020-01-31 | 70 | 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| ADBE | 2016-05-31 | 2022-01-31 | 69 | 2016, 2017, 2018, 2019, 2020, 2021, 2022 |
| AVGO | 2014-11-28 | 2026-12-31 | 67 | 2014, 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| GMAB.CO | 2014-01-31 | 2022-03-31 | 65 | 2014, 2015, 2016, 2017, 2018, 2020, 2021, 2022 |
| PANW | 2015-06-30 | 2025-08-29 | 64 | 2015, 2016, 2019, 2020, 2022, 2023, 2024, 2025 |
| 6920.T | 2017-06-30 | 2023-02-28 | 64 | 2017, 2018, 2019, 2020, 2021, 2022, 2023 |
| DOL.TO | 2012-12-31 | 2026-04-30 | 64 | 2012, 2013, 2014, 2016, 2017, 2018, 2023, 2024, 2025, 2026 |
| 0700.HK | 2014-01-31 | 2019-03-29 | 63 | 2014, 2015, 2016, 2017, 2018, 2019 |
| CPRT | 2017-05-31 | 2024-11-29 | 63 | 2017, 2018, 2019, 2020, 2021, 2023, 2024 |
| NOW | 2015-04-30 | 2025-09-30 | 62 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| EVO.ST | 2017-10-31 | 2022-08-31 | 59 | 2017, 2018, 2019, 2020, 2021, 2022 |
| VEEV | 2017-05-31 | 2022-03-31 | 59 | 2017, 2018, 2019, 2020, 2021, 2022 |
| FTNT | 2012-11-30 | 2023-10-31 | 59 | 2012, 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2023 |
| NVMI.TA | 2017-12-29 | 2026-12-31 | 58 | 2017, 2018, 2019, 2021, 2022, 2023, 2025, 2026 |
| NEM.DE | 2015-08-31 | 2021-02-26 | 58 | 2015, 2016, 2017, 2018, 2019, 2020, 2021 |
| META | 2015-01-30 | 2026-03-31 | 57 | 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| 7453.T | 2014-12-31 | 2026-12-31 | 56 | 2014, 2015, 2016, 2017, 2024, 2025, 2026 |
| MC.PA | 2018-03-30 | 2023-08-31 | 54 | 2018, 2019, 2020, 2021, 2022, 2023 |
| KLAC | 2012-11-30 | 2026-05-29 | 54 | 2012, 2017, 2018, 2020, 2021, 2022, 2023, 2026 |
| TSLA | 2013-11-29 | 2023-01-31 | 53 | 2013, 2014, 2015, 2016, 2020, 2021, 2022, 2023 |
| ERF.PA | 2012-11-30 | 2022-05-31 | 53 | 2012, 2013, 2014, 2017, 2018, 2021, 2022 |
| REGN | 2012-11-30 | 2024-03-29 | 52 | 2012, 2013, 2014, 2015, 2016, 2023, 2024 |
| PME.AX | 2021-04-30 | 2026-04-30 | 52 | 2021, 2022, 2023, 2024, 2025, 2026 |
| ALL.AX | 2015-04-30 | 2025-10-31 | 52 | 2015, 2016, 2017, 2018, 2019, 2025 |
| BKNG | 2012-11-30 | 2025-12-31 | 51 | 2012, 2013, 2014, 2015, 2024, 2025 |
| SAF.PA | 2014-04-30 | 2026-04-30 | 47 | 2014, 2018, 2019, 2020, 2024, 2025, 2026 |
| FIX | 2023-02-28 | 2026-12-31 | 47 | 2023, 2024, 2025, 2026 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 20, 2013: 33, 2014: 44, 2015: 59, 2016: 58, 2017: 50, 2018: 53, 2019: 55, 2020: 51, 2021: 64, 2022: 64, 2023: 27, 2024: 38, 2025: 53, 2026: 57. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| CSU.TO | 2012-11-30 | 2025-09-30 | 80 | 2012, 2013, 2014, 2015, 2016, 2017, 2020, 2021, 2024, 2025 |
| 2382.HK | 2014-04-30 | 2022-02-28 | 75 | 2014, 2015, 2016, 2017, 2018, 2019, 2021, 2022 |
| AXON | 2014-11-28 | 2026-04-30 | 75 | 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| MELI | 2017-07-31 | 2025-10-31 | 73 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| AMZN | 2012-11-30 | 2021-06-30 | 72 | 2012, 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| DXCM | 2014-02-28 | 2022-03-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| NFLX | 2014-04-30 | 2020-01-31 | 70 | 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| LOTB.BR | 2015-12-31 | 2025-04-30 | 68 | 2015, 2016, 2017, 2021, 2022, 2023, 2024, 2025 |
| NVDA | 2017-07-31 | 2026-11-30 | 67 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| SHOP.TO | 2018-10-31 | 2026-10-30 | 66 | 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| TDG | 2012-11-30 | 2025-10-31 | 64 | 2012, 2013, 2014, 2015, 2016, 2017, 2020, 2025 |
| ANET | 2017-07-31 | 2026-12-31 | 64 | 2017, 2018, 2019, 2024, 2025, 2026 |
| NOW | 2015-07-31 | 2025-09-30 | 59 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| MPWR | 2015-06-30 | 2022-11-30 | 59 | 2015, 2016, 2017, 2018, 2021, 2022 |
| VEEV | 2017-05-31 | 2022-03-31 | 59 | 2017, 2018, 2019, 2020, 2021, 2022 |
| AVGO | 2015-04-30 | 2026-12-31 | 56 | 2015, 2016, 2017, 2018, 2025, 2026 |
| TSLA | 2013-11-29 | 2023-01-31 | 53 | 2013, 2014, 2015, 2016, 2020, 2021, 2022, 2023 |
| ERF.PA | 2012-11-30 | 2022-05-31 | 53 | 2012, 2013, 2014, 2017, 2018, 2021, 2022 |
| PME.AX | 2021-04-30 | 2026-04-30 | 52 | 2021, 2022, 2023, 2024, 2025, 2026 |
| FTNT | 2015-11-30 | 2023-10-31 | 50 | 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| DOL.TO | 2013-05-31 | 2024-06-28 | 50 | 2013, 2014, 2016, 2017, 2018, 2023, 2024 |
| EVO.ST | 2018-07-31 | 2022-08-31 | 50 | 2018, 2019, 2020, 2021, 2022 |
| ADBE | 2017-11-30 | 2021-10-29 | 48 | 2017, 2018, 2019, 2020, 2021 |
| 0700.HK | 2015-04-30 | 2019-03-29 | 48 | 2015, 2016, 2017, 2018, 2019 |
| FIX | 2023-02-28 | 2026-12-31 | 47 | 2023, 2024, 2025, 2026 |
| NTRA | 2021-01-29 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| PANW | 2015-11-30 | 2025-06-30 | 44 | 2015, 2016, 2019, 2020, 2022, 2023, 2024, 2025 |
| TEAM | 2018-12-31 | 2022-06-30 | 43 | 2018, 2019, 2020, 2021, 2022 |
| FTAI | 2018-06-29 | 2026-10-30 | 41 | 2018, 2024, 2025, 2026 |
| REGN | 2012-12-31 | 2016-03-31 | 40 | 2012, 2013, 2014, 2015, 2016 |
| HTHT | 2014-07-31 | 2019-09-30 | 39 | 2014, 2016, 2017, 2018, 2019 |
| PWR | 2023-10-31 | 2026-12-31 | 39 | 2023, 2024, 2025, 2026 |
| PGHN.SW | 2016-05-31 | 2022-04-29 | 39 | 2016, 2017, 2018, 2021, 2022 |
| XYZ | 2018-10-31 | 2022-05-31 | 39 | 2018, 2019, 2020, 2021, 2022 |
| INCY | 2014-04-30 | 2026-12-31 | 38 | 2014, 2015, 2016, 2017, 2026 |
| CCL-B.TO | 2014-10-31 | 2017-11-30 | 38 | 2014, 2015, 2016, 2017 |
| BKNG | 2012-11-30 | 2024-12-31 | 37 | 2012, 2013, 2014, 2015, 2024 |
| TWLO | 2019-04-30 | 2022-04-29 | 37 | 2019, 2020, 2021, 2022 |
| SMCI | 2015-02-27 | 2025-08-29 | 36 | 2015, 2016, 2024, 2025 |
| CNC | 2012-11-30 | 2016-12-30 | 35 | 2012, 2013, 2014, 2015, 2016 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 10, 2013: 20, 2014: 23, 2015: 21, 2016: 22, 2017: 22, 2018: 24, 2019: 17, 2020: 16, 2021: 14, 2022: 24, 2023: 22, 2024: 20, 2025: 21, 2026: 20. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| 2382.HK | 2014-04-30 | 2018-08-31 | 42 | 2014, 2015, 2016, 2017, 2018 |
| DXCM | 2014-02-28 | 2020-07-31 | 39 | 2014, 2015, 2016, 2019, 2020 |
| TSLA | 2013-11-29 | 2022-09-30 | 39 | 2013, 2014, 2015, 2020, 2021, 2022 |
| NVDA | 2017-07-31 | 2025-09-30 | 38 | 2017, 2018, 2021, 2022, 2024, 2025 |
| SHOP.TO | 2018-10-31 | 2021-11-30 | 38 | 2018, 2019, 2020, 2021 |
| FIX | 2023-02-28 | 2026-07-31 | 32 | 2023, 2024, 2025, 2026 |
| NFLX | 2014-04-30 | 2019-03-29 | 31 | 2014, 2015, 2016, 2017, 2018, 2019 |
| 6920.T | 2019-10-31 | 2022-02-28 | 29 | 2019, 2020, 2021, 2022 |
| AXON | 2014-12-31 | 2025-06-30 | 29 | 2014, 2015, 2019, 2020, 2024, 2025 |
| CSU.TO | 2012-11-30 | 2016-05-31 | 28 | 2012, 2013, 2014, 2015, 2016 |
| HTHT | 2016-11-30 | 2019-03-29 | 28 | 2016, 2017, 2018, 2019 |
| ANET | 2017-08-31 | 2024-12-31 | 26 | 2017, 2018, 2024 |
| EVO.ST | 2018-07-31 | 2022-01-31 | 25 | 2018, 2020, 2021, 2022 |
| PLTR | 2024-09-30 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| FTAI | 2024-01-31 | 2026-02-27 | 23 | 2024, 2025, 2026 |
| VEEV | 2017-05-31 | 2020-06-30 | 22 | 2017, 2018, 2019, 2020 |
| 0027.HK | 2012-11-30 | 2014-07-31 | 21 | 2012, 2013, 2014 |
| FTNT | 2019-11-29 | 2023-05-31 | 20 | 2019, 2021, 2022, 2023 |
| REA.AX | 2013-01-31 | 2014-08-29 | 20 | 2013, 2014 |
| TWLO | 2019-04-30 | 2020-10-30 | 19 | 2019, 2020 |
| MELI | 2017-07-31 | 2020-12-31 | 18 | 2017, 2018, 2019, 2020 |
| AVGO | 2015-04-30 | 2016-09-30 | 18 | 2015, 2016 |
| CRDO | 2025-05-30 | 2026-10-30 | 18 | 2025, 2026 |
| PME.AX | 2022-06-30 | 2025-08-29 | 17 | 2022, 2023, 2024, 2025 |
| ERF.PA | 2012-11-30 | 2014-03-31 | 17 | 2012, 2013, 2014 |
| TEAM | 2018-12-31 | 2020-05-29 | 17 | 2018, 2019, 2020 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| REGN | 2012-12-31 | 2015-01-30 | 17 | 2012, 2013, 2014, 2015 |
| PANW | 2015-11-30 | 2023-04-28 | 17 | 2015, 2016, 2022, 2023 |
| SMCI | 2015-02-27 | 2025-03-31 | 16 | 2015, 2016, 2024, 2025 |
| INCY | 2014-08-29 | 2015-11-30 | 16 | 2014, 2015 |
| AMZN | 2016-04-29 | 2018-08-31 | 15 | 2016, 2017, 2018 |
| INSM | 2025-01-31 | 2026-04-30 | 15 | 2025, 2026 |
| GMAB.CO | 2015-06-30 | 2017-09-29 | 14 | 2015, 2016, 2017 |
| LOTB.BR | 2016-01-29 | 2024-02-29 | 14 | 2016, 2017, 2022, 2023, 2024 |
| CCL-B.TO | 2014-10-31 | 2017-04-28 | 14 | 2014, 2015, 2016, 2017 |
| SE | 2020-12-31 | 2022-01-31 | 14 | 2020, 2021, 2022 |
| WTC.AX | 2022-05-31 | 2023-07-31 | 14 | 2022, 2023 |
| TFII.TO | 2013-03-29 | 2023-03-31 | 14 | 2013, 2022, 2023 |
| XYZ | 2018-10-31 | 2021-10-29 | 13 | 2018, 2019, 2021 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 10, 2013: 20, 2014: 23, 2015: 21, 2016: 22, 2017: 22, 2018: 24, 2019: 17, 2020: 16, 2021: 14, 2022: 24, 2023: 22, 2024: 20, 2025: 21, 2026: 20. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| 2382.HK | 2014-04-30 | 2018-08-31 | 42 | 2014, 2015, 2016, 2017, 2018 |
| DXCM | 2014-02-28 | 2020-07-31 | 39 | 2014, 2015, 2016, 2019, 2020 |
| TSLA | 2013-11-29 | 2022-09-30 | 39 | 2013, 2014, 2015, 2020, 2021, 2022 |
| NVDA | 2017-07-31 | 2025-09-30 | 38 | 2017, 2018, 2021, 2022, 2024, 2025 |
| SHOP.TO | 2018-10-31 | 2021-11-30 | 38 | 2018, 2019, 2020, 2021 |
| FIX | 2023-02-28 | 2026-07-31 | 32 | 2023, 2024, 2025, 2026 |
| NFLX | 2014-04-30 | 2019-03-29 | 31 | 2014, 2015, 2016, 2017, 2018, 2019 |
| 6920.T | 2019-10-31 | 2022-02-28 | 29 | 2019, 2020, 2021, 2022 |
| AXON | 2014-12-31 | 2025-06-30 | 29 | 2014, 2015, 2019, 2020, 2024, 2025 |
| CSU.TO | 2012-11-30 | 2016-05-31 | 28 | 2012, 2013, 2014, 2015, 2016 |
| HTHT | 2016-11-30 | 2019-03-29 | 28 | 2016, 2017, 2018, 2019 |
| ANET | 2017-08-31 | 2024-12-31 | 26 | 2017, 2018, 2024 |
| EVO.ST | 2018-07-31 | 2022-01-31 | 25 | 2018, 2020, 2021, 2022 |
| PLTR | 2024-09-30 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| FTAI | 2024-01-31 | 2026-02-27 | 23 | 2024, 2025, 2026 |
| VEEV | 2017-05-31 | 2020-06-30 | 22 | 2017, 2018, 2019, 2020 |
| 0027.HK | 2012-11-30 | 2014-07-31 | 21 | 2012, 2013, 2014 |
| FTNT | 2019-11-29 | 2023-05-31 | 20 | 2019, 2021, 2022, 2023 |
| REA.AX | 2013-01-31 | 2014-08-29 | 20 | 2013, 2014 |
| TWLO | 2019-04-30 | 2020-10-30 | 19 | 2019, 2020 |
| MELI | 2017-07-31 | 2020-12-31 | 18 | 2017, 2018, 2019, 2020 |
| AVGO | 2015-04-30 | 2016-09-30 | 18 | 2015, 2016 |
| CRDO | 2025-05-30 | 2026-10-30 | 18 | 2025, 2026 |
| PME.AX | 2022-06-30 | 2025-08-29 | 17 | 2022, 2023, 2024, 2025 |
| ERF.PA | 2012-11-30 | 2014-03-31 | 17 | 2012, 2013, 2014 |
| TEAM | 2018-12-31 | 2020-05-29 | 17 | 2018, 2019, 2020 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| REGN | 2012-12-31 | 2015-01-30 | 17 | 2012, 2013, 2014, 2015 |
| PANW | 2015-11-30 | 2023-04-28 | 17 | 2015, 2016, 2022, 2023 |
| SMCI | 2015-02-27 | 2025-03-31 | 16 | 2015, 2016, 2024, 2025 |
| INCY | 2014-08-29 | 2015-11-30 | 16 | 2014, 2015 |
| AMZN | 2016-04-29 | 2018-08-31 | 15 | 2016, 2017, 2018 |
| INSM | 2025-01-31 | 2026-04-30 | 15 | 2025, 2026 |
| GMAB.CO | 2015-06-30 | 2017-09-29 | 14 | 2015, 2016, 2017 |
| LOTB.BR | 2016-01-29 | 2024-02-29 | 14 | 2016, 2017, 2022, 2023, 2024 |
| CCL-B.TO | 2014-10-31 | 2017-04-28 | 14 | 2014, 2015, 2016, 2017 |
| SE | 2020-12-31 | 2022-01-31 | 14 | 2020, 2021, 2022 |
| WTC.AX | 2022-05-31 | 2023-07-31 | 14 | 2022, 2023 |
| TFII.TO | 2013-03-29 | 2023-03-31 | 14 | 2013, 2022, 2023 |
| XYZ | 2018-10-31 | 2021-10-29 | 13 | 2018, 2019, 2021 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 10, 2013: 16, 2014: 20, 2015: 23, 2016: 19, 2017: 21, 2018: 21, 2019: 19, 2020: 18, 2021: 16, 2022: 29, 2023: 25, 2024: 20, 2025: 17, 2026: 19. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| 6920.T | 2017-06-30 | 2023-01-31 | 53 | 2017, 2018, 2019, 2020, 2021, 2022, 2023 |
| NVDA | 2017-04-28 | 2025-03-31 | 48 | 2017, 2018, 2021, 2022, 2023, 2024, 2025 |
| SHOP.TO | 2017-12-29 | 2021-11-30 | 47 | 2017, 2018, 2019, 2020, 2021 |
| TSLA | 2013-11-29 | 2022-09-30 | 39 | 2013, 2014, 2015, 2020, 2021, 2022 |
| 2382.HK | 2014-04-30 | 2018-07-31 | 36 | 2014, 2015, 2016, 2017, 2018 |
| ANET | 2017-08-31 | 2024-06-28 | 35 | 2017, 2018, 2022, 2023, 2024 |
| GMAB.CO | 2014-01-31 | 2017-05-31 | 33 | 2014, 2015, 2016, 2017 |
| DXCM | 2014-02-28 | 2020-07-31 | 32 | 2014, 2015, 2016, 2019, 2020 |
| FIX | 2023-02-28 | 2026-07-31 | 25 | 2023, 2024, 2025, 2026 |
| HTHT | 2016-11-30 | 2019-03-29 | 25 | 2016, 2017, 2018, 2019 |
| EVO.ST | 2018-07-31 | 2022-01-31 | 25 | 2018, 2020, 2021, 2022 |
| PANW | 2015-06-30 | 2023-11-30 | 24 | 2015, 2016, 2022, 2023 |
| PLTR | 2024-09-30 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| NFLX | 2014-04-30 | 2019-02-28 | 23 | 2014, 2015, 2016, 2017, 2018, 2019 |
| AXON | 2013-08-30 | 2024-04-30 | 23 | 2013, 2014, 2015, 2019, 2020, 2024 |
| FTAI | 2023-12-29 | 2026-02-27 | 22 | 2023, 2024, 2025, 2026 |
| AVGO | 2014-11-28 | 2016-09-30 | 21 | 2014, 2015, 2016 |
| TEAM | 2018-08-31 | 2020-05-29 | 21 | 2018, 2019, 2020 |
| NEM.DE | 2015-09-30 | 2019-01-31 | 20 | 2015, 2016, 2017, 2019 |
| PNDORA.CO | 2014-03-31 | 2016-05-31 | 20 | 2014, 2015, 2016 |
| 0027.HK | 2012-11-30 | 2014-05-30 | 19 | 2012, 2013, 2014 |
| WTC.AX | 2018-11-30 | 2023-07-31 | 19 | 2018, 2019, 2022, 2023 |
| APP | 2024-11-29 | 2026-06-30 | 19 | 2024, 2025, 2026 |
| CRDO | 2025-02-28 | 2026-10-30 | 19 | 2025, 2026 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| TWLO | 2019-04-30 | 2020-09-30 | 17 | 2019, 2020 |
| ERF.PA | 2012-11-30 | 2014-02-28 | 16 | 2012, 2013, 2014 |
| GILD | 2013-02-28 | 2014-09-30 | 16 | 2013, 2014 |
| ALL.AX | 2016-07-29 | 2017-10-31 | 16 | 2016, 2017 |
| SE | 2020-12-31 | 2025-08-29 | 15 | 2020, 2021, 2022, 2025 |
| VRT | 2024-04-30 | 2025-06-30 | 15 | 2024, 2025 |
| REA.AX | 2013-02-28 | 2014-05-30 | 15 | 2013, 2014 |
| INSM | 2025-02-28 | 2026-04-30 | 14 | 2025, 2026 |
| FTNT | 2018-11-30 | 2023-03-31 | 14 | 2018, 2019, 2022, 2023 |
| 8136.T | 2023-03-31 | 2024-04-30 | 14 | 2023, 2024 |
| REGN | 2012-11-30 | 2013-12-31 | 14 | 2012, 2013 |
| INCY | 2014-09-30 | 2015-09-30 | 13 | 2014, 2015 |
| ULTA | 2012-11-30 | 2023-04-28 | 13 | 2012, 2013, 2016, 2017, 2022, 2023 |
| OKTA | 2019-11-29 | 2020-11-30 | 13 | 2019, 2020 |
| AMZN | 2016-04-29 | 2017-04-28 | 13 | 2016, 2017 |

**Stock-level V-shape channel** (the storm rule's credit gate — HY OAS +1.5 points since the index peak, then 5% under its 1-month high — with each stock's own confirmation, stop and exit; a fall of 25%+ from the stock's own peak; one trade per stock per episode). Leverage variants: 1x all; 2x on the list's quality top quartile; 2x all; 3x top quartile; 3x top quartile + 2x rest; stop-sized (3x if the stop is within 5%, else 2x).

Episodes for G15.Q75.G67 (names on the list at entry; returns unlevered, per trade):

| Episode (index peak) | Trades | via third / double bottom | Median fall | Median stop gap | Win rate | Avg return | Median return | Stopped | Exit at peak | Kept on at 1x after | Top-quartile names | Median days |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018-08-29 | 33 | 19 / 14 | 39% | 6.3% | 61% | +17.9% | +20.7% | 13 | 17 | 12 | 7 | 63 |
| 2020-02-19 | 51 | 41 / 10 | 38% | 6.2% | 63% | +20.9% | +25.3% | 19 | 30 | 15 | 12 | 25 |
| 2025-02-19 | 46 | 32 / 14 | 40% | 4.8% | 50% | +19.1% | +9.0% | 23 | 22 | 16 | 9 | 44 |

The trades, G15.Q75.G67 (multiplier under '2x top-quartile'):

| Episode | Ticker | Stock peak (date) | Low (date) | Fall | Via | Entry (date, price) | Stop gap | Exit (date, price) | Reason | Return | Top quartile | Mult |
|---|---|---|---|---:|---|---|---:|---|---|---:|---|---:|
| 2018-08-29 | ZS | 47.26 (2018-08-27) | 32.25 (2018-11-20) | 32% | third | 2019-01-04, 41.77 | 10.8% | 2019-01-31, 48.37 | peak | +15.8% |  | 1x |
| 2018-08-29 | PANW | 38.54 (2018-08-29) | 27.24 (2018-11-19) | 29% | db | 2019-01-04, 30.73 | 7.8% | 2019-02-25, 38.98 | peak | +26.8% |  | 1x |
| 2018-08-29 | GMAB.CO | 235.06 (2017-09-08) | 121.07 (2018-10-25) | 48% | third | 2019-01-07, 167.25 | 4.9% | 2019-01-15, 158.86 | stop | -5.0% |  | 1x |
| 2018-08-29 | 0669.HK | 5.67 (2018-01-03) | 3.93 (2018-10-30) | 31% | third | 2019-01-07, 4.60 | 1.9% | 2019-02-26, 5.72 | peak | +24.3% |  | 1x |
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
| 2018-08-29 | 6920.T | 19.91 (2018-03-08) | 10.87 (2018-10-29) | 45% | db | 2019-01-18, 13.43 | 18.2% | 2019-03-22, 20.68 | peak | +54.0% |  | 1x |
| 2018-08-29 | P | 26.56 (2018-08-24) | 14.80 (2018-12-24) | 44% | db | 2019-01-18, 17.77 | 13.2% | 2019-06-27, 15.35 | stop | -13.6% |  | 1x |
| 2018-08-29 | LITE | 73.20 (2018-03-14) | 37.50 (2018-11-12) | 49% | db | 2019-01-18, 47.03 | 20.2% | 2019-11-27, 73.91 | peak | +57.2% |  | 1x |
| 2018-08-29 | CVNA | 12.61 (2018-08-29) | 5.97 (2018-12-21) | 53% | db | 2019-01-24, 7.68 | 21.4% | 2019-04-11, 12.71 | peak | +65.5% |  | 1x |
| 2018-08-29 | NVMI.TA | 3185.82 (2018-06-06) | 2131.70 (2018-12-24) | 33% | db | 2019-01-24, 2403.40 | 7.7% | 2019-09-26, 3210.01 | peak | +33.6% |  | 1x |
| 2018-08-29 | 000660.KS | 78.79 (2018-05-23) | 46.13 (2018-12-20) | 41% | db | 2019-01-24, 57.06 | 17.9% | 2020-01-13, 79.97 | peak | +40.1% | yes | 2x |
| 2018-08-29 | RMS.PA | 660.65 (2018-05-22) | 492.58 (2019-01-03) | 25% | third | 2019-01-31, 565.04 | 2.9% | 2019-06-11, 661.20 | peak | +17.0% | yes | 2x |
| 2018-08-29 | META | 215.27 (2018-07-25) | 122.79 (2018-12-24) | 43% | third | 2019-02-01, 164.01 | 6.3% | 2020-01-09, 216.06 | peak | +31.7% |  | 1x |
| 2018-08-29 | AXON | 74.89 (2018-07-23) | 39.74 (2018-12-24) | 47% | third | 2019-02-05, 52.50 | 2.0% | 2019-02-08, 51.43 | stop | -2.0% | yes | 2x |
| 2018-08-29 | BIM.PA | 90.95 (2018-06-14) | 56.52 (2019-01-03) | 38% | third | 2019-02-06, 68.25 | 0.4% | 2019-02-07, 67.99 | stop | -0.4% |  | 1x |
| 2018-08-29 | ALL.AX | 21.56 (2018-07-30) | 13.19 (2018-12-24) | 39% | third | 2019-02-07, 16.07 | 0.5% | 2019-02-08, 15.59 | stop | -3.0% |  | 1x |
| 2018-08-29 | ANET | 19.29 (2018-08-24) | 11.81 (2018-12-24) | 39% | third | 2019-02-12, 14.90 | 4.0% | 2019-03-21, 19.69 | peak | +32.1% |  | 1x |
| 2018-08-29 | MU | 61.04 (2018-05-29) | 28.29 (2018-12-24) | 54% | third | 2019-02-13, 40.63 | 3.5% | 2019-03-05, 38.98 | stop | -4.1% | yes | 2x |
| 2018-08-29 | IPN.PA | 159.48 (2018-08-29) | 110.97 (2019-02-12) | 30% | third | 2019-02-19, 128.88 | 1.4% | 2019-02-25, 118.99 | stop | -7.7% | yes | 2x |
| 2018-08-29 | 2382.HK | 20.59 (2018-06-12) | 7.32 (2019-01-03) | 64% | third | 2019-04-05, 11.86 | 1.0% | 2019-04-16, 11.73 | stop | -1.0% |  | 1x |
| 2018-08-29 | 7974.T | 36.46 (2018-03-22) | 20.36 (2018-12-26) | 44% | db | 2019-04-12, 24.60 | 14.0% | 2020-04-14, 35.43 | time | +44.0% |  | 1x |
| 2018-08-29 | PAH3.DE | 66.42 (2018-01-16) | 40.16 (2019-01-03) | 40% | third | 2019-04-17, 50.58 | 3.3% | 2019-04-25, 48.82 | stop | -3.5% |  | 1x |
| 2020-02-19 | PDD | 43.53 (2019-11-05) | 31.77 (2020-03-18) | 27% | third | 2020-03-25, 37.26 | 4.2% | 2020-03-27, 35.32 | stop | -5.2% |  | 1x |
| 2020-02-19 | RMS.PA | 764.07 (2020-01-17) | 547.97 (2020-03-18) | 28% | third | 2020-03-25, 671.68 | 7.7% | 2020-04-01, 618.53 | stop | -7.9% |  | 1x |
| 2020-02-19 | MDB | 180.09 (2020-02-19) | 98.97 (2020-03-16) | 45% | third | 2020-03-25, 134.30 | 6.2% | 2020-04-02, 125.08 | stop | -6.9% |  | 1x |
| 2020-02-19 | FTNT | 24.27 (2020-02-06) | 15.14 (2020-03-16) | 38% | third | 2020-03-25, 19.39 | 6.2% | 2020-05-07, 27.02 | peak | +39.4% | yes | 2x |
| 2020-02-19 | ZS | 88.21 (2019-07-26) | 39.50 (2020-03-12) | 55% | third | 2020-03-25, 59.13 | 5.7% | 2020-05-29, 98.09 | peak | +65.9% |  | 1x |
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
| 2020-02-19 | INDU-C.ST | 22.80 (2020-02-12) | 14.88 (2020-03-18) | 35% | db | 2020-03-30, 16.86 | 11.6% | 2020-08-12, 22.81 | peak | +35.3% |  | 1x |
| 2020-02-19 | IHG.L | 0.89 (2019-07-29) | 0.35 (2020-03-19) | 60% | third | 2020-03-31, 0.55 | 3.8% | 2020-04-01, 0.49 | stop | -10.1% |  | 1x |
| 2020-02-19 | DPLM.L | 27.72 (2020-02-19) | 15.19 (2020-03-19) | 45% | third | 2020-03-31, 19.95 | 2.9% | 2020-04-01, 18.58 | stop | -6.8% |  | 1x |
| 2020-02-19 | HLMA.L | 29.01 (2020-02-06) | 19.37 (2020-03-23) | 33% | third | 2020-03-31, 23.75 | 4.9% | 2020-04-06, 22.58 | stop | -5.0% |  | 1x |
| 2020-02-19 | EVO.ST | 42.10 (2020-02-19) | 27.03 (2020-03-19) | 36% | third | 2020-03-31, 33.36 | 3.9% | 2020-04-14, 45.45 | peak | +36.2% | yes | 2x |
| 2020-02-19 | GMAB.CO | 242.38 (2020-02-11) | 171.59 (2020-03-16) | 29% | third | 2020-03-31, 203.39 | 4.0% | 2020-05-01, 245.20 | peak | +20.6% |  | 1x |
| 2020-02-19 | NTRA | 40.40 (2019-11-19) | 17.27 (2020-03-18) | 57% | third | 2020-03-31, 29.86 | 16.3% | 2020-05-07, 43.51 | peak | +45.7% |  | 1x |
| 2020-02-19 | 3690.HK | 14.67 (2020-01-15) | 9.33 (2020-03-19) | 36% | third | 2020-03-31, 12.08 | 8.0% | 2020-05-13, 15.24 | peak | +26.2% |  | 1x |
| 2020-02-19 | CSL.AX | 205.89 (2020-02-19) | 140.95 (2020-03-20) | 32% | third | 2020-03-31, 165.82 | 1.9% | 2020-11-16, 209.20 | peak | +26.2% |  | 1x |
| 2020-02-19 | GOOGL | 75.47 (2020-02-19) | 52.17 (2020-03-23) | 31% | db | 2020-04-06, 58.56 | 7.6% | 2020-07-10, 76.17 | peak | +30.1% |  | 1x |
| 2020-02-19 | INDU-A.ST | 23.43 (2020-02-14) | 14.88 (2020-03-18) | 37% | db | 2020-04-06, 17.38 | 14.3% | 2020-09-02, 23.43 | peak | +34.9% |  | 1x |
| 2020-02-19 | 0669.HK | 7.98 (2020-02-14) | 4.78 (2020-03-23) | 40% | third | 2020-04-08, 6.20 | 5.7% | 2020-06-02, 8.00 | peak | +29.0% |  | 1x |
| 2020-02-19 | PGHN.SW | 755.96 (2020-02-19) | 447.55 (2020-03-23) | 41% | third | 2020-04-08, 570.20 | 3.5% | 2020-07-13, 761.33 | peak | +33.5% | yes | 2x |
| 2020-02-19 | WDAY | 224.30 (2019-07-11) | 113.87 (2020-03-18) | 49% | db | 2020-04-08, 142.11 | 18.3% | 2020-08-28, 243.88 | peak | +71.6% |  | 1x |
| 2020-02-19 | META | 220.94 (2020-01-29) | 144.51 (2020-03-16) | 35% | third | 2020-04-09, 173.40 | 2.0% | 2020-04-21, 169.05 | stop | -2.5% |  | 1x |
| 2020-02-19 | STMN.SW | 99.89 (2020-01-22) | 54.38 (2020-03-19) | 46% | third | 2020-04-09, 74.26 | 6.3% | 2020-05-04, 69.38 | stop | -6.6% |  | 1x |
| 2020-02-19 | XYZ | 85.24 (2020-02-19) | 38.09 (2020-03-20) | 55% | third | 2020-04-09, 59.21 | 9.1% | 2020-06-02, 88.00 | peak | +48.6% |  | 1x |
| 2020-02-19 | CRM | 188.73 (2020-02-19) | 121.63 (2020-03-16) | 36% | third | 2020-04-09, 151.23 | 4.8% | 2020-07-06, 193.47 | peak | +27.9% |  | 1x |
| 2020-02-19 | PANW | 42.48 (2019-02-27) | 22.10 (2020-03-18) | 48% | third | 2020-04-09, 29.65 | 2.5% | 2020-07-31, 42.65 | peak | +43.9% |  | 1x |
| 2020-02-19 | ALL.AX | 23.20 (2020-01-17) | 8.07 (2020-03-23) | 65% | third | 2020-04-15, 14.02 | 6.5% | 2020-04-16, 12.90 | stop | -8.0% |  | 1x |
| 2020-02-19 | NOW | 71.54 (2020-02-19) | 49.91 (2020-04-03) | 30% | third | 2020-04-15, 59.18 | 3.5% | 2020-05-05, 74.13 | peak | +25.3% | yes | 2x |
| 2020-02-19 | MELI | 742.74 (2020-02-19) | 447.34 (2020-04-01) | 40% | third | 2020-04-15, 588.64 | 7.3% | 2020-05-06, 742.88 | peak | +26.2% |  | 1x |
| 2020-02-19 | SOBI.ST | 23.95 (2019-04-04) | 12.72 (2020-03-23) | 47% | third | 2020-04-15, 16.87 | 2.4% | 2020-09-17, 24.19 | peak | +43.4% |  | 1x |
| 2020-02-19 | INSM | 33.98 (2020-02-05) | 13.63 (2020-03-23) | 60% | db | 2020-04-17, 19.33 | 27.0% | 2020-09-16, 34.50 | peak | +78.5% |  | 1x |
| 2020-02-19 | P | 23.38 (2019-04-03) | 8.76 (2020-03-18) | 63% | third | 2020-04-27, 14.24 | 4.3% | 2020-05-01, 13.37 | stop | -6.1% |  | 1x |
| 2020-02-19 | SOON.SW | 234.52 (2020-02-14) | 134.80 (2020-03-23) | 43% | third | 2020-05-06, 171.74 | 2.2% | 2020-05-14, 166.53 | stop | -3.0% | yes | 2x |
| 2020-02-19 | WTC.AX | 25.83 (2019-09-09) | 5.99 (2020-03-19) | 77% | third | 2020-05-08, 12.74 | 1.1% | 2020-05-12, 12.37 | stop | -2.9% |  | 1x |
| 2020-02-19 | KRX.IR | 65.11 (2020-02-19) | 41.38 (2020-03-19) | 36% | third | 2020-05-08, 51.48 | 4.2% | 2020-07-06, 65.19 | peak | +26.6% |  | 1x |
| 2020-02-19 | FUTU | 17.90 (2019-04-01) | 8.02 (2020-03-23) | 55% | third | 2020-05-11, 11.83 | 4.3% | 2020-06-02, 18.22 | peak | +54.1% |  | 1x |
| 2020-02-19 | EL.PA | 141.09 (2020-01-17) | 90.51 (2020-04-01) | 36% | third | 2020-05-12, 107.44 | 0.1% | 2020-05-13, 103.20 | stop | -3.9% |  | 1x |
| 2020-02-19 | IPN.PA | 130.92 (2019-03-19) | 37.46 (2020-03-18) | 71% | third | 2020-05-21, 69.37 | 1.1% | 2021-05-21, 97.20 | time | +40.1% | yes | 2x |
| 2020-02-19 | TDG | 546.83 (2020-01-23) | 204.29 (2020-03-18) | 63% | third | 2020-05-27, 361.86 | 12.0% | 2021-05-26, 516.17 | time | +42.6% |  | 1x |
| 2025-02-19 | CRWD | 113.84 (2025-02-18) | 77.21 (2025-03-10) | 32% | third | 2025-04-11, 94.47 | 5.3% | 2025-05-23, 113.90 | peak | +20.6% |  | 1x |
| 2025-02-19 | 7936.T | 24.10 (2025-02-18) | 18.06 (2025-04-07) | 25% | db | 2025-04-11, 19.98 | 7.6% | 2025-06-02, 24.31 | peak | +21.7% | yes | 2x |
| 2025-02-19 | AXON | 710.01 (2025-02-18) | 496.65 (2025-02-25) | 30% | third | 2025-04-14, 574.83 | 1.2% | 2025-04-17, 559.53 | stop | -2.7% |  | 1x |
| 2025-02-19 | NTRA | 177.00 (2025-02-05) | 132.23 (2025-04-08) | 25% | third | 2025-04-14, 148.45 | 0.9% | 2025-04-21, 142.23 | stop | -4.2% |  | 1x |
| 2025-02-19 | TOST | 43.54 (2024-11-29) | 30.03 (2025-04-08) | 31% | third | 2025-04-15, 34.85 | 0.9% | 2025-04-16, 34.29 | stop | -1.6% |  | 1x |
| 2025-02-19 | PLTR | 124.62 (2025-02-18) | 74.01 (2025-04-04) | 41% | third | 2025-04-15, 98.40 | 7.6% | 2025-04-21, 90.80 | stop | -7.7% |  | 1x |
| 2025-02-19 | ZS | 242.49 (2024-02-27) | 174.67 (2025-04-04) | 28% | third | 2025-04-15, 204.64 | 3.6% | 2025-04-21, 193.70 | stop | -5.3% |  | 1x |
| 2025-02-19 | ADYEN.AS | 1935.60 (2025-02-18) | 1355.27 (2025-04-07) | 30% | third | 2025-04-15, 1641.30 | 5.6% | 2025-06-05, 1947.69 | peak | +18.7% |  | 1x |
| 2025-02-19 | ALL.AX | 48.24 (2025-02-19) | 33.23 (2025-04-07) | 31% | third | 2025-04-21, 38.49 | 0.7% | 2025-04-22, 38.20 | stop | -0.7% | yes | 2x |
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
| 2025-02-19 | PME.AX | 187.49 (2025-02-19) | 105.29 (2025-04-07) | 44% | third | 2025-04-25, 133.38 | 0.5% | 2025-07-03, 201.16 | peak | +50.8% | yes | 2x |
| 2025-02-19 | NU | 15.89 (2024-11-11) | 9.60 (2025-04-04) | 40% | third | 2025-04-25, 12.01 | 2.6% | 2025-09-15, 15.91 | peak | +32.5% |  | 1x |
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
| 2025-02-19 | BS6.SI | 2.15 (2025-02-19) | 1.25 (2025-04-09) | 42% | third | 2025-05-08, 1.57 | 1.2% | 2025-05-23, 1.52 | stop | -3.1% | yes | 2x |
| 2025-02-19 | DDOG | 168.65 (2024-12-06) | 87.00 (2025-04-08) | 48% | db | 2025-05-08, 109.22 | 18.6% | 2025-11-06, 190.82 | peak | +74.7% |  | 1x |
| 2025-02-19 | IOT | 60.96 (2025-02-18) | 33.46 (2025-04-04) | 45% | third | 2025-05-09, 43.30 | 1.6% | 2025-06-10, 41.94 | stop | -3.1% |  | 1x |
| 2025-02-19 | ALAB | 145.81 (2024-12-26) | 52.94 (2025-04-04) | 64% | db | 2025-05-12, 80.28 | 32.2% | 2025-08-06, 174.39 | peak | +117.2% |  | 1x |
| 2025-02-19 | PDD | 157.57 (2024-05-24) | 88.35 (2025-04-10) | 44% | third | 2025-05-13, 119.45 | 6.7% | 2025-05-27, 102.98 | stop | -13.8% |  | 1x |
| 2025-02-19 | BZ | 21.66 (2024-05-20) | 13.04 (2025-04-21) | 40% | third | 2025-05-13, 16.91 | 5.9% | 2025-08-21, 22.53 | peak | +33.2% | yes | 2x |
| 2025-02-19 | WTC.AX | 94.29 (2024-10-01) | 45.49 (2025-04-07) | 52% | third | 2025-05-13, 64.85 | 4.8% | 2025-09-03, 61.37 | stop | -5.4% |  | 1x |
| 2025-02-19 | 4568.T | 40.09 (2024-08-29) | 20.69 (2025-04-11) | 48% | db | 2025-05-27, 25.56 | 16.3% | 2025-07-07, 21.00 | stop | -17.8% |  | 1x |
| 2025-02-19 | LOTB.BR | 13433.67 (2024-10-17) | 8336.51 (2025-04-07) | 38% | third | 2025-05-28, 10219.22 | 1.8% | 2025-05-29, 9992.33 | stop | -2.2% |  | 1x |
| 2025-02-19 | UTHR | 410.00 (2024-11-08) | 278.89 (2025-04-10) | 32% | third | 2025-06-03, 324.20 | 0.5% | 2025-06-05, 319.71 | stop | -1.4% |  | 1x |
| 2025-02-19 | MDB | 451.52 (2024-02-23) | 145.85 (2025-04-08) | 68% | db | 2025-06-05, 225.38 | 32.7% | 2026-06-08, 352.56 | time | +56.4% |  | 1x |
| 2025-02-19 | LLY | 945.62 (2024-08-30) | 706.82 (2025-05-23) | 25% | third | 2025-06-11, 800.81 | 1.8% | 2025-06-17, 783.61 | stop | -2.1% |  | 1x |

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
| FICO | 2021 | 2012-11-30 | 2016-07-29 | +1782% |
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
| ORLY | 2015 | 2011-12-30 | 2011-12-30 | +1923% |
| MA | 2015 | 2011-12-30 | 2011-12-30 | +1903% |
| ADBE | 2016 | 2012-01-31 | 2012-01-31 | +2124% |
| ISRG | 2018 | 2011-12-30 | 2011-12-30 | +1087% |
| MSFT | 2016 | 2013-10-31 | 2013-10-31 | +1818% |

## 6. Data coverage

- FMP symbols requested: 1230; with income statements: 1229; with ≥ 40 quarters (10y): 1103; median first quarter: 2001-12-31; median earnings rows: 72
- Tickers with usable quarters: 1229; median quarters per ticker: 74; earliest usable quarter overall: 1985-01-31

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
