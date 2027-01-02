# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-02 07:29 UTC · 229 month-ends 2007-12-31 → 2026-12-31 · 941 tickers with prices · 966 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 12385 | +0.5% | +1.6% | +3.4% | +7.2% | 50% | +19.2% | +1.1% |
| 2 | 12632 | +0.3% | +0.9% | +1.8% | +3.9% | 51% | +15.9% | -2.2% |
| 3 | 12735 | +0.3% | +0.8% | +1.5% | +3.1% | 51% | +15.0% | -3.0% |
| 4 | 12817 | +0.3% | +1.2% | +2.4% | +4.8% | 53% | +16.7% | -1.3% |
| 5 | 12821 | +0.4% | +1.0% | +1.8% | +4.4% | 53% | +16.3% | -1.8% |
| 6 | 12718 | +0.6% | +1.5% | +3.0% | +6.0% | 54% | +17.9% | -0.2% |
| 7 | 12746 | +0.4% | +1.4% | +3.3% | +7.1% | 55% | +19.0% | +0.9% |
| 8 | 12661 | +0.6% | +1.9% | +3.6% | +6.8% | 54% | +18.8% | +0.7% |
| 9 | 12606 | +0.6% | +1.8% | +4.2% | +8.5% | 57% | +20.4% | +2.3% |
| 10 | 12376 | +0.8% | +2.4% | +4.9% | +9.9% | 56% | +21.8% | +3.7% |

Top decile minus bottom decile, 12M excess return: **+2.6 pp**; rank correlation of decile vs 12M excess: **0.62**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 118734 | 13.3% | 3.0% | 5.7% |
| Score decile 10 | 11606 | 18.7% | 4.6% | 8.1% |
| Score decile 1 | 11622 | 15.4% | 4.4% | 6.8% |
| Score top quintile ∩ buy state | 8277 | 18.1% | 4.6% | 7.0% |
| Score top decile ∩ buy state | 4359 | 18.9% | 5.5% | 8.2% |
| Financials lane top decile ∩ buy state | 667 | 15.0% | 1.5% | 5.7% |
| Current gates proxy | 11654 | 17.0% | 4.9% | 8.8% |
| Inflection (buy state + accelerating growth) | 14553 | 16.0% | 4.0% | 5.9% |
| Score top quintile ∩ buy state OR Inflection | 18581 | 15.8% | 3.7% | 5.7% |
| Buy state, any score (all tickers) | 47084 | 12.8% | 2.7% | 5.5% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +12.0% / 60% (n=7195)
- 2020–22: +3.1% / 48% (n=2114)
- 2023–26: +9.4% / 50% (n=2297)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 63993 | +0.7% / +0.3% | 52% | +2.1% / +1.0% | 53% | +7.3% / +2.3% | 53% | +0.1% | +0.3% |
| Caution | 31061 | +0.3% / +0.1% | 51% | +0.8% / +0.2% | 51% | +3.5% / +0.1% | 50% | -0.0% | -1.1% |
| Ignition | 12 | +4.4% / +1.4% | 67% | +11.1% / +1.3% | 50% | +26.7% / +1.7% | 55% | +4.1% | +23.0% |
| Pullback-buy | 269 | +0.3% / -0.6% | 46% | +0.8% / -0.2% | 49% | +4.6% / +1.1% | 52% | +0.2% | +0.7% |
| Breakout | 5980 | +0.3% / +0.0% | 50% | +0.7% / -0.4% | 49% | +5.7% / +1.2% | 52% | -0.1% | +1.9% |
| Confirmed trend | 43909 | +0.3% / +0.1% | 51% | +0.9% / +0.1% | 50% | +5.6% / +1.3% | 52% | +0.1% | +1.8% |
| Base | 47296 | +0.1% / +0.0% | 50% | +0.5% / +0.1% | 50% | +2.4% / +0.2% | 50% | -0.2% | -1.6% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 7139 | +0.9% | +3.0% | +11.6% | 59% |
| Caution | 3872 | +0.4% | +1.8% | +7.4% | 54% |
| Pullback-buy | 65 | +2.8% | +2.6% | +5.0% | 56% |
| Breakout | 1077 | +0.5% | +1.0% | +8.9% | 54% |
| Confirmed trend | 7557 | +0.7% | +2.2% | +10.0% | 55% |
| Base | 5299 | +0.6% | +1.3% | +6.3% | 56% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2007-12-31 → 2026-11-30 (228 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +13.8% | +24.8% | 0.64 | -38.8% | 50% | 4 |
| Financials lane: top quintile ∩ Buy state | +12.6% | +17.8% | 0.76 | -27.3% | 57% | 7 |
| Score top decile | +18.5% | +20.4% | 0.94 | -50.3% | 67% | 54 |
| Score top quintile ∩ Buy state | +16.7% | +19.5% | 0.89 | -49.0% | 61% | 39 |
| Score top decile ∩ Buy state | +18.5% | +20.8% | 0.93 | -46.4% | 63% | 21 |
| Score top decile ∩ Confirmed trend | +20.1% | +21.1% | 0.98 | -43.8% | 64% | 18 |
| Buy state only (all tickers) | +13.0% | +15.9% | 0.85 | -47.0% | 66% | 219 |
| Inflection (buy state + accelerating growth) | +15.1% | +18.1% | 0.87 | -46.0% | 61% | 68 |
| Score top quintile ∩ Buy state OR Inflection | +15.1% | +17.6% | 0.89 | -45.9% | 62% | 86 |
| Current gates proxy (beat≥2Q, rev≥20%) | +21.1% | +21.8% | 0.99 | -57.1% | 65% | 56 |
| 12-1 momentum top decile (all) | +19.3% | +20.5% | 0.97 | -52.5% | 67% | 84 |
| Scored universe (equal weight) | +15.1% | +17.7% | 0.89 | -45.9% | 65% | 552 |
| All tickers (equal weight) | +13.6% | +17.8% | 0.81 | -49.5% | 65% | 840 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +21.7% | +18.2% | 1.18 | -28.0% | 58% | 21 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +22.6% | +18.6% | 1.20 | -30.8% | 59% | 18 |
| Score top decile + NDX storm-warning regime | +20.4% | +16.7% | 1.20 | -21.7% | 61% | 54 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +18.0% | +15.8% | 1.14 | -22.8% | 57% | 68 |
| Scored universe (equal weight) + NDX storm-warning regime | +16.2% | +14.2% | 1.14 | -21.2% | 58% | 552 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +22.0% | +18.4% | 1.18 | -26.1% | 58% | 21 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +22.9% | +18.7% | 1.20 | -29.1% | 59% | 18 |
| Score top decile + NDX storm-warning, all-or-nothing | +20.7% | +16.8% | 1.21 | -21.7% | 61% | 54 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +18.0% | +15.9% | 1.13 | -22.8% | 57% | 68 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +16.2% | +14.5% | 1.12 | -23.9% | 59% | 552 |
| S&P 500 | +8.7% | +15.6% | 0.62 | -47.5% | 63% |  |
| S&P 500 + NDX storm-warning regime | +11.0% | +12.7% | 0.89 | -19.1% | 57% |  |
| MSCI ACWI (ETF) | +8.1% | +16.5% | 0.55 | -51.7% | 62% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **1775** across 746 tickers (1376 episodes in names with fundamentals). Median gain 180%, median length 635 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 1775 | 92% | **73%** | 39% | 43% |
| Technical buy state (any) | with fundamentals | 1376 | 93% | **75%** | 40% | 44% |
| Score top quintile | with fundamentals | 1376 | 51% | **40%** | 32% |  |
| Score top quintile ∩ buy state | with fundamentals | 1376 | 43% | **29%** | 16% | 30% |
| Current gates proxy | with fundamentals | 1376 | 35% | **23%** | 16% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 1376 | 75% | **52%** | 26% | 34% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 1376 | 80% | **57%** | 29% | 37% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=1736): median drawdown from peak when the state first turned Caution/Exit **-17%**; median worst drawdown in the 12 months after the peak -38%; episodes with no Caution/Exit within the sample: 2%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2008 | 247 | 22% | 32% | 40% | 64% |
| 2009 | 102 | 21% | 39% | 49% | 61% |
| 2010 | 22 | 36% | 50% | 50% | 59% |
| 2011 | 33 | 21% | 55% | 55% | 73% |
| 2012 | 77 | 31% | 57% | 62% | 91% |
| 2013 | 28 | 46% | 54% | 57% | 89% |
| 2014 | 12 | 42% | 58% | 67% | 92% |
| 2015 | 15 | 67% | 87% | 93% | 100% |
| 2016 | 72 | 36% | 68% | 72% | 86% |
| 2017 | 25 | 52% | 76% | 80% | 92% |
| 2018 | 27 | 70% | 93% | 96% | 100% |
| 2019 | 44 | 64% | 75% | 84% | 89% |
| 2020 | 334 | 16% | 47% | 50% | 71% |
| 2021 | 8 | 0% | 25% | 25% | 38% |
| 2022 | 109 | 50% | 64% | 70% | 78% |
| 2023 | 65 | 35% | 71% | 74% | 86% |
| 2024 | 60 | 42% | 68% | 77% | 87% |
| 2025 | 82 | 20% | 51% | 55% | 80% |
| 2026 | 14 | 0% | 0% | 0% | 7% |

**The 25 largest episodes (names with fundamentals):**

| Ticker | Start | Peak | Gain | Score+state flag | Captured | Inflection flag | Captured | Union caught | Exit drawdown |
|---|---|---|---:|---|---:|---|---:|---|---:|
| ESLT.TA | 2010-03-25 | 2011-04-04 | +8352% | – |  | 2011-03-31 | 0% | no | -99% |
| SHOP.TO | 2016-01-13 | 2021-11-19 | +7789% | 2017-01-31 | 42% | 2016-07-29 | 63% | yes | -20% |
| SMCI | 2020-03-18 | 2024-03-13 | +7335% | 2022-08-31 | 24% | 2021-02-26 | 48% | yes | -34% |
| FIX | 2020-03-16 | 2026-06-22 | +6683% | 2021-01-29 | 56% | 2021-01-29 | 56% | yes | -25% |
| SNDK | 2025-02-13 | 2026-06-25 | +6386% | 2026-05-29 | 1% | 2026-01-30 | 5% | yes | -48% |
| 285A.T | 2024-12-18 | 2026-06-22 | +6359% | 2026-05-29 | 1% | 2026-02-27 | 6% | yes | -57% |
| DIM.PA | 2012-03-22 | 2021-09-10 | +5991% | 2013-07-31 | 43% | 2015-10-30 | 17% | yes | -16% |
| TDG | 2008-10-27 | 2020-01-23 | +5776% | 2009-08-31 | 57% | 2009-08-31 | 57% | yes | -51% |
| VIPS | 2012-03-23 | 2015-04-10 | +5355% | 2013-03-29 | 17% | 2013-03-29 | 17% | yes | -26% |
| FICO | 2008-11-19 | 2020-12-17 | +4596% | 2016-07-29 | 7% | 2012-01-31 | 30% | yes | -15% |
| CLS.TO | 2022-08-26 | 2026-06-02 | +4284% | 2025-07-31 | 3% | 2024-04-30 | 23% | yes | -30% |
| REGN | 2009-02-27 | 2015-08-05 | +4057% | 2012-10-31 | 8% | 2009-07-31 | 66% | yes | -21% |
| VRT | 2022-06-13 | 2026-05-14 | +3915% | 2023-12-29 | 18% | 2023-04-28 | 62% | yes | -36% |
| GMAB.CO | 2011-09-13 | 2017-09-08 | +3615% | 2014-11-28 | 10% | 2012-08-31 | 47% | yes | -14% |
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
| URI | 2008-11-19 | 2014-11-25 | +2309% | 2013-02-28 | 5% | 2011-11-30 | 14% | yes | -14% |
| RHM.DE | 2021-04-06 | 2025-09-24 | +2288% | 2025-05-30 | 0% | 2022-03-31 | 46% | yes | -16% |

## 7. Daily cadence — buy the day the confirmation prints (vs acting at month-ends)

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.


**Universe: core list + fintech add-on** (financials-lane names in the pooled growth top 5% with quality above the bottom quarter join the list; exclusions kept).

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +20.8% | -38.3% | 2026-11-20 | 1.06 | 1815 | 37% | +6.4% | -2.5% | 6% | 0% | 57 / 94 | 25.1 | 44 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +20.3% | -35.6% | 2026-11-20 | 1.06 | 1815 | 37% | +6.4% | -2.5% | 6% | 0% | 57 / 94 | 25.1 | 44 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +20.3% | -30.6% | 2018-12-24 | 1.06 | 1612 | 39% | +6.7% | -2.3% | 6% | 0% | 70 / 101 | 24.1 | 44 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +22.7% | -30.4% | 2026-11-20 | 1.14 | 1086 | 43% | +10.8% | -2.3% | 9% | 0% | 104 / 143 | 22.9 | 44 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +22.3% | -28.0% | 2023-03-13 | 1.16 | 1086 | 43% | +10.8% | -2.3% | 9% | 0% | 104 / 143 | 22.9 | 44 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +20.6% | -28.2% | 2011-10-07 | 1.09 | 985 | 43% | +9.0% | -2.9% | 8% | 0% | 104 / 142 | 21.0 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +23.2% | -27.6% | 2018-12-24 | 1.15 | 897 | 47% | +13.4% | -0.8% | 10% | 1% | 129 / 174 | 23.0 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +22.9% | -26.7% | 2018-12-24 | 1.19 | 897 | 47% | +13.4% | -0.8% | 10% | 1% | 129 / 174 | 23.0 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +22.2% | -27.2% | 2023-02-24 | 1.15 | 897 | 49% | +13.3% | -0.4% | 10% | 1% | 129 / 174 | 23.0 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +21.1% | -27.8% | 2011-10-07 | 1.11 | 847 | 46% | +10.9% | -1.7% | 9% | 0% | 123 / 165 | 20.7 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +22.7% | -27.4% | 2018-12-24 | 1.22 | 1084 | 47% | +12.8% | -1.3% | 10% | 1% | 131 / 177 | 28.2 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +22.7% | -27.7% | 2018-12-24 | 1.24 | 1125 | 47% | +13.1% | -1.0% | 10% | 1% | 132 / 179 | 29.7 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +22.1% | -26.1% | 2011-10-03 | 1.20 | 879 | 50% | +26.1% | +0.0% | 14% | 3% | 188 / 314 | 40.7 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +22.7% | -26.7% | 2023-03-13 | 1.19 | 830 | 49% | +21.9% | -0.6% | 13% | 3% | 163 / 273 | 33.4 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +22.9% | -29.2% | 2011-11-25 | 1.16 | 894 | 48% | +15.1% | -0.8% | 11% | 2% | 138 / 197 | 26.0 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +23.0% | -29.2% | 2018-12-24 | 1.18 | 899 | 48% | +15.2% | -0.9% | 12% | 2% | 136 / 193 | 25.6 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +24.1% | -27.5% | 2018-12-24 | 1.22 | 911 | 48% | +16.2% | -0.8% | 12% | 2% | 137 / 192 | 25.8 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +20.2% | -27.4% | 2018-12-24 | 1.18 | 897 | 47% | +13.4% | -0.8% | 10% | 1% | 129 / 174 | 23.0 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +17.4% | -30.7% | 2019-03-06 | 1.07 | 897 | 47% | +13.4% | -0.8% | 10% | 1% | 129 / 174 | 23.0 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +19.4% | -30.4% | 2022-06-13 | 1.08 | 897 | 47% | +13.4% | -0.8% | 10% | 1% | 129 / 174 | 23.0 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +20.7% | -50.9% | 2009-03-20 | 0.96 | 897 | 47% | +13.4% | -0.8% | 10% | 1% | 129 / 174 | 23.0 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +19.6% | -26.8% | 2018-12-24 | 1.11 | 924 | 49% | +9.0% | -0.3% | 8% | 1% | 105 / 150 | 20.5 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +21.9% | -26.7% | 2018-12-24 | 1.17 | 909 | 48% | +12.1% | -0.8% | 10% | 1% | 123 / 167 | 22.4 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +21.9% | -28.4% | 2023-02-24 | 1.14 | 758 | 44% | +12.0% | -2.6% | 9% | 1% | 118 / 164 | 18.3 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +22.1% | -26.7% | 2018-12-24 | 1.18 | 871 | 48% | +13.1% | -0.8% | 10% | 1% | 129 / 174 | 22.4 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +22.5% | -27.5% | 2023-02-24 | 1.19 | 822 | 47% | +13.1% | -1.2% | 10% | 1% | 129 / 173 | 21.0 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +22.4% | -29.5% | 2018-12-24 | 1.19 | 749 | 47% | +13.3% | -1.2% | 10% | 1% | 129 / 174 | 19.3 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +21.1% | -28.7% | 2023-02-24 | 1.12 | 670 | 47% | +13.0% | -1.2% | 9% | 1% | 128 / 171 | 16.9 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +25.6% | -26.7% | 2018-12-24 | 1.30 | 1149 | 47% | +14.5% | -0.9% | 10% | 1% | 117 / 161 | 27.3 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +25.0% | -27.3% | 2025-04-07 | 1.26 | 1149 | 48% | +14.2% | -0.8% | 11% | 1% | 117 / 161 | 27.3 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +17.0% | -28.0% | 2011-11-25 | 1.03 | 897 | 47% | +13.4% | -0.8% | 10% | 1% | 129 / 174 | 23.0 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +19.1% | -29.6% | 2011-11-25 | 1.10 | 897 | 47% | +13.4% | -0.8% | 10% | 1% | 129 / 174 | 23.0 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +17.0% | -28.1% | 2022-08-26 | 1.01 | 897 | 47% | +13.4% | -0.8% | 10% | 1% | 129 / 174 | 23.0 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +19.3% | -26.5% | 2011-12-28 | 1.11 | 897 | 47% | +13.4% | -0.8% | 10% | 1% | 129 / 174 | 23.0 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +29.4% | -30.6% | 2023-10-27 | 1.26 | 897 | 47% | +13.4% | -0.8% | 10% | 1% | 129 / 174 | 23.0 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +25.3% | -28.4% | 2023-02-24 | 1.21 | 897 | 47% | +13.4% | -0.8% | 10% | 1% | 129 / 174 | 23.0 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +24.2% | -27.7% | 2023-02-24 | 1.20 | 897 | 47% | +13.4% | -0.8% | 10% | 1% | 129 / 174 | 23.0 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +22.5% | -26.7% | 2018-12-24 | 1.18 | 1004 | 47% | +13.5% | -1.1% | 11% | 1% | 120 / 165 | 24.1 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +23.2% | -27.8% | 2020-04-03 | 1.20 | 1004 | 47% | +13.5% | -1.1% | 11% | 1% | 120 / 165 | 24.1 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +26.1% | -31.0% | 2020-04-03 | 1.27 | 1004 | 47% | +13.5% | -1.1% | 11% | 1% | 120 / 165 | 24.1 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +24.0% | -28.8% | 2020-04-03 | 1.22 | 1004 | 47% | +13.5% | -1.1% | 11% | 1% | 120 / 165 | 24.1 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +26.9% | -32.1% | 2020-04-03 | 1.28 | 1004 | 47% | +13.5% | -1.1% | 11% | 1% | 120 / 165 | 24.1 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +27.1% | -32.0% | 2020-04-03 | 1.29 | 1004 | 47% | +13.5% | -1.1% | 11% | 1% | 120 / 165 | 24.1 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +23.4% | -28.3% | 2020-04-03 | 1.20 | 1027 | 48% | +13.3% | -0.8% | 10% | 1% | 112 / 158 | 23.6 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +26.0% | -31.7% | 2020-04-03 | 1.27 | 1027 | 48% | +13.3% | -0.8% | 10% | 1% | 112 / 158 | 23.6 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +26.5% | -32.8% | 2020-04-03 | 1.27 | 1027 | 48% | +13.3% | -0.8% | 10% | 1% | 112 / 158 | 23.6 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +26.9% | -32.7% | 2020-04-03 | 1.28 | 1027 | 48% | +13.3% | -0.8% | 10% | 1% | 112 / 158 | 23.6 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +24.1% | -29.1% | 2023-03-13 | 1.18 | 934 | 46% | +13.2% | -1.2% | 10% | 1% | 131 / 176 | 23.6 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +28.7% | -29.1% | 2023-03-13 | 1.29 | 934 | 46% | +13.2% | -1.2% | 10% | 1% | 131 / 176 | 23.6 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +27.5% | -26.7% | 2018-12-24 | 1.29 | 897 | 47% | +13.4% | -0.8% | 10% | 1% | 129 / 174 | 23.0 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +24.7% | -30.6% | 2023-10-27 | 1.15 | 897 | 47% | +13.4% | -0.8% | 10% | 1% | 129 / 174 | 23.0 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +27.4% | -32.0% | 2023-10-27 | 1.19 | 897 | 47% | +13.4% | -0.8% | 10% | 1% | 129 / 174 | 23.0 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +22.5% | -29.2% | 2023-02-24 | 1.15 | 897 | 47% | +13.4% | -0.8% | 10% | 1% | 129 / 174 | 23.0 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +23.8% | -30.6% | 2023-10-27 | 1.10 | 897 | 47% | +13.4% | -0.8% | 10% | 1% | 129 / 174 | 23.0 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +25.5% | -30.6% | 2023-10-27 | 1.14 | 897 | 47% | +13.4% | -0.8% | 10% | 1% | 129 / 174 | 23.0 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +24.5% | -30.3% | 2023-10-27 | 1.17 | 897 | 47% | +13.4% | -0.8% | 10% | 1% | 129 / 174 | 23.0 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +29.1% | -30.3% | 2023-10-27 | 1.27 | 897 | 47% | +13.4% | -0.8% | 10% | 1% | 129 / 174 | 23.0 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +32.0% | -31.7% | 2023-10-27 | 1.31 | 897 | 47% | +13.4% | -0.8% | 10% | 1% | 129 / 174 | 23.0 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +27.2% | -26.7% | 2018-12-24 | 1.28 | 897 | 47% | +13.4% | -0.8% | 10% | 1% | 129 / 174 | 23.0 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +28.2% | -30.3% | 2023-10-27 | 1.22 | 897 | 47% | +13.4% | -0.8% | 10% | 1% | 129 / 174 | 23.0 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +30.0% | -30.3% | 2023-10-27 | 1.26 | 897 | 47% | +13.4% | -0.8% | 10% | 1% | 129 / 174 | 23.0 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +26.4% | -30.3% | 2023-10-27 | 1.19 | 897 | 47% | +13.4% | -0.8% | 10% | 1% | 129 / 174 | 23.0 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +27.8% | -30.3% | 2023-10-27 | 1.22 | 897 | 47% | +13.4% | -0.8% | 10% | 1% | 129 / 174 | 23.0 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +28.8% | -30.3% | 2023-10-27 | 1.24 | 897 | 47% | +13.4% | -0.8% | 10% | 1% | 129 / 174 | 23.0 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +29.5% | -30.3% | 2023-10-27 | 1.26 | 897 | 47% | +13.4% | -0.8% | 10% | 1% | 129 / 174 | 23.0 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm, 2x in V windows | +30.4% | -26.7% | 2018-12-24 | 1.40 | 1149 | 47% | +14.5% | -0.9% | 10% | 1% | 117 / 161 | 27.3 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +32.9% | -30.1% | 2023-10-27 | 1.36 | 1149 | 47% | +14.5% | -0.9% | 10% | 1% | 117 / 161 | 27.3 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed [executed one close later] | +31.2% | -30.8% | 2023-10-27 | 1.30 | 1149 | 48% | +14.2% | -0.8% | 11% | 1% | 117 / 161 | 27.3 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm, 2x in V windows | +30.5% | -26.7% | 2018-12-24 | 1.39 | 1126 | 48% | +16.5% | -0.8% | 12% | 1% | 128 / 171 | 28.3 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +33.2% | -30.2% | 2010-07-02 | 1.35 | 1126 | 48% | +16.5% | -0.8% | 12% | 1% | 128 / 171 | 28.3 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm, 2x in V windows | +30.4% | -28.1% | 2018-12-24 | 1.38 | 1097 | 48% | +16.5% | -0.6% | 12% | 1% | 133 / 178 | 28.7 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +33.1% | -30.5% | 2010-07-02 | 1.34 | 1097 | 48% | +16.5% | -0.6% | 12% | 1% | 133 / 178 | 28.7 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm, 2x in V windows | +29.8% | -29.5% | 2026-11-20 | 1.35 | 1136 | 48% | +16.1% | -1.0% | 12% | 1% | 131 / 175 | 29.3 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +32.5% | -30.2% | 2010-07-02 | 1.32 | 1136 | 48% | +16.1% | -1.0% | 12% | 1% | 131 / 175 | 29.3 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +29.3% | -30.1% | 2023-10-27 | 1.29 | 1149 | 47% | +14.5% | -0.9% | 10% | 1% | 117 / 161 | 27.3 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book [executed one close later] | +28.2% | -30.8% | 2023-10-27 | 1.25 | 1149 | 48% | +14.2% | -0.8% | 11% | 1% | 117 / 161 | 27.3 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +30.7% | -30.1% | 2023-10-27 | 1.31 | 1149 | 47% | +14.5% | -0.9% | 10% | 1% | 117 / 161 | 27.3 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book [executed one close later] | +29.2% | -30.8% | 2023-10-27 | 1.26 | 1149 | 48% | +14.2% | -0.8% | 11% | 1% | 117 / 161 | 27.3 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +31.7% | -30.1% | 2023-10-27 | 1.33 | 1149 | 47% | +14.5% | -0.9% | 10% | 1% | 117 / 161 | 27.3 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book [executed one close later] | +30.2% | -30.8% | 2023-10-27 | 1.28 | 1149 | 48% | +14.2% | -0.8% | 11% | 1% | 117 / 161 | 27.3 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +32.5% | -30.1% | 2023-10-27 | 1.35 | 1149 | 47% | +14.5% | -0.9% | 10% | 1% | 117 / 161 | 27.3 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +31.0% | -30.8% | 2023-10-27 | 1.30 | 1149 | 48% | +14.2% | -0.8% | 11% | 1% | 117 / 161 | 27.3 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +22.7% | -31.8% | 2026-11-20 | 1.13 | 1033 | 48% | +13.1% | -0.8% | 10% | 2% | 132 / 175 | 26.6 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +22.2% | -29.3% | 2018-12-24 | 1.15 | 1033 | 48% | +13.1% | -0.8% | 10% | 2% | 132 / 175 | 26.6 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +21.3% | -28.5% | 2023-03-15 | 1.13 | 1041 | 47% | +11.3% | -1.3% | 9% | 1% | 124 / 163 | 25.1 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +20.2% | -48.1% | 2009-03-20 | 0.93 | 1033 | 48% | +13.1% | -0.8% | 10% | 2% | 132 / 175 | 26.6 | 44 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +28.8% | -29.3% | 2018-12-24 | 1.23 | 1033 | 48% | +13.1% | -0.8% | 10% | 2% | 132 / 175 | 26.6 | 44 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +21.5% | -36.5% | 2026-11-20 | 1.02 | 817 | 46% | +10.6% | -2.1% | 8% | 1% | 118 / 157 | 18.9 | 44 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +21.2% | -32.0% | 2026-11-20 | 1.04 | 817 | 46% | +10.6% | -2.1% | 8% | 1% | 118 / 157 | 18.9 | 44 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +21.2% | -30.9% | 2019-01-14 | 1.03 | 768 | 47% | +9.8% | -1.5% | 8% | 1% | 118 / 155 | 17.6 | 44 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +23.5% | -28.8% | 2026-11-20 | 1.14 | 912 | 48% | +15.3% | -0.5% | 12% | 2% | 152 / 193 | 26.3 | 44 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +22.8% | -27.3% | 2023-03-13 | 1.15 | 912 | 48% | +15.3% | -0.5% | 12% | 2% | 152 / 193 | 26.3 | 44 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +22.9% | -30.2% | 2023-03-13 | 1.15 | 923 | 48% | +14.1% | -0.6% | 11% | 1% | 123 / 179 | 24.7 | 44 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +19.9% | -27.5% | 2018-12-24 | 1.13 | 912 | 48% | +15.3% | -0.5% | 12% | 2% | 152 / 193 | 26.3 | 44 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +16.8% | -29.5% | 2019-03-06 | 1.02 | 912 | 48% | +15.3% | -0.5% | 12% | 2% | 152 / 193 | 26.3 | 44 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +19.0% | -31.0% | 2008-10-28 | 1.03 | 912 | 48% | +15.3% | -0.5% | 12% | 2% | 152 / 193 | 26.3 | 44 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +20.4% | -53.8% | 2008-10-28 | 0.92 | 912 | 48% | +15.3% | -0.5% | 12% | 2% | 152 / 193 | 26.3 | 44 |
| Db10.U75.Dn30 | daily | Caution/Exit | drift | storm | +24.8% | -35.4% | 2026-11-25 | 1.10 | 1079 | 35% | +6.7% | -2.8% | 7% | 0% | 56 / 92 | 14.5 | 25 |
| Db10.U75.Dn30 | daily | Caution/Exit | monthly EW | storm | +24.3% | -32.7% | 2026-11-25 | 1.11 | 1079 | 35% | +6.7% | -2.8% | 7% | 0% | 56 / 92 | 14.5 | 25 |
| Db10.U75.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.3% | -29.3% | 2026-11-25 | 1.07 | 954 | 37% | +6.8% | -2.5% | 7% | 0% | 70 / 98 | 13.7 | 25 |
| Db10.U75.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.2% | -29.1% | 2011-12-21 | 1.14 | 615 | 42% | +11.4% | -3.1% | 11% | 0% | 99 / 139 | 12.7 | 25 |
| Db10.U75.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.2% | -28.3% | 2011-12-21 | 1.18 | 615 | 42% | +11.4% | -3.1% | 11% | 0% | 99 / 139 | 12.7 | 25 |
| Db10.U75.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.0% | -26.5% | 2011-08-19 | 1.08 | 550 | 41% | +8.6% | -4.1% | 10% | 0% | 99 / 135 | 11.2 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +26.4% | -28.0% | 2011-11-25 | 1.15 | 507 | 49% | +15.2% | -0.7% | 12% | 1% | 126 / 169 | 12.9 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.2% | -27.2% | 2011-11-25 | 1.18 | 507 | 49% | +15.2% | -0.7% | 12% | 1% | 126 / 169 | 12.9 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +25.8% | -25.9% | 2025-04-07 | 1.17 | 507 | 49% | +15.1% | -0.7% | 11% | 1% | 126 / 169 | 12.9 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -25.7% | 2018-12-24 | 1.09 | 475 | 45% | +10.6% | -2.9% | 10% | 0% | 115 / 155 | 11.1 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.8% | -26.4% | 2018-12-24 | 1.15 | 507 | 49% | +15.2% | -0.7% | 12% | 1% | 126 / 169 | 12.9 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.1% | -32.3% | 2019-03-06 | 1.03 | 507 | 49% | +15.2% | -0.7% | 12% | 1% | 126 / 169 | 12.9 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.3% | -28.6% | 2022-02-22 | 1.09 | 507 | 49% | +15.2% | -0.7% | 12% | 1% | 126 / 169 | 12.9 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.7% | -50.3% | 2008-10-09 | 1.01 | 507 | 49% | +15.2% | -0.7% | 12% | 1% | 126 / 169 | 12.9 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +29.5% | -27.7% | 2011-11-25 | 1.31 | 741 | 49% | +17.1% | -0.5% | 12% | 1% | 112 / 155 | 17.2 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +29.2% | -26.6% | 2025-04-07 | 1.29 | 741 | 49% | +16.7% | -0.5% | 12% | 1% | 112 / 155 | 17.2 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +36.6% | -32.8% | 2023-10-27 | 1.36 | 741 | 49% | +17.1% | -0.5% | 12% | 1% | 112 / 155 | 17.2 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +35.4% | -34.0% | 2023-10-27 | 1.32 | 741 | 49% | +16.7% | -0.5% | 12% | 1% | 112 / 155 | 17.2 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +26.9% | -28.1% | 2011-08-22 | 1.18 | 603 | 49% | +15.4% | -0.8% | 12% | 1% | 134 / 175 | 15.9 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.1% | -27.8% | 2011-08-22 | 1.20 | 603 | 49% | +15.4% | -0.8% | 12% | 1% | 134 / 175 | 15.9 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +24.2% | -29.3% | 2011-08-22 | 1.14 | 616 | 47% | +11.7% | -1.9% | 11% | 1% | 121 / 159 | 14.7 | 25 |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.5% | -33.3% | 2011-12-19 | 1.02 | 479 | 46% | +11.3% | -2.3% | 9% | 1% | 118 / 153 | 10.8 | 25 |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.4% | -32.6% | 2011-12-19 | 1.04 | 479 | 46% | +11.3% | -2.3% | 9% | 1% | 118 / 153 | 10.8 | 25 |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +22.9% | -35.7% | 2011-12-19 | 0.93 | 448 | 47% | +9.6% | -2.3% | 9% | 1% | 116 / 149 | 9.9 | 25 |
| Db10.U75.Dn30 | month-end | Caution/Exit | drift | storm | +28.1% | -27.5% | 2026-11-20 | 1.20 | 530 | 49% | +18.9% | -0.3% | 14% | 2% | 153 / 198 | 15.7 | 25 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | storm | +27.2% | -26.5% | 2011-08-22 | 1.21 | 530 | 49% | +18.9% | -0.3% | 14% | 2% | 153 / 198 | 15.7 | 25 |
| Db10.U75.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +26.2% | -28.9% | 2018-12-24 | 1.17 | 545 | 48% | +15.7% | -0.6% | 13% | 1% | 125 / 178 | 14.6 | 25 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.8% | -28.0% | 2018-12-24 | 1.19 | 530 | 49% | +18.9% | -0.3% | 14% | 2% | 153 / 198 | 15.7 | 25 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.2% | -33.0% | 2019-03-06 | 1.08 | 530 | 49% | +18.9% | -0.3% | 14% | 2% | 153 / 198 | 15.7 | 25 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +23.3% | -29.7% | 2008-10-27 | 1.12 | 530 | 49% | +18.9% | -0.3% | 14% | 2% | 153 / 198 | 15.7 | 25 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | none | +25.6% | -52.4% | 2008-10-27 | 1.03 | 530 | 49% | +18.9% | -0.3% | 14% | 2% | 153 / 198 | 15.7 | 25 |
| Ab10.U75.An30 | daily | Caution/Exit | drift | storm | +25.1% | -36.9% | 2026-11-25 | 1.11 | 1100 | 35% | +6.9% | -2.9% | 7% | 0% | 54 / 92 | 14.8 | 25 |
| Ab10.U75.An30 | daily | Caution/Exit | monthly EW | storm | +24.6% | -33.7% | 2026-11-25 | 1.12 | 1100 | 35% | +6.9% | -2.9% | 7% | 0% | 54 / 92 | 14.8 | 25 |
| Ab10.U75.An30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.7% | -30.9% | 2026-11-25 | 1.08 | 974 | 37% | +7.0% | -2.6% | 7% | 0% | 70 / 98 | 14.1 | 25 |
| Ab10.U75.An30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.8% | -29.1% | 2011-12-21 | 1.17 | 626 | 43% | +12.2% | -2.8% | 11% | 0% | 100 / 141 | 13.1 | 25 |
| Ab10.U75.An30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.9% | -28.3% | 2011-12-21 | 1.20 | 626 | 43% | +12.2% | -2.8% | 11% | 0% | 100 / 141 | 13.1 | 25 |
| Ab10.U75.An30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.2% | -26.5% | 2011-08-19 | 1.12 | 561 | 40% | +9.4% | -4.1% | 10% | 0% | 99 / 136 | 11.5 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.2% | -28.0% | 2011-11-25 | 1.18 | 514 | 49% | +16.2% | -0.5% | 12% | 1% | 126 / 171 | 13.3 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.0% | -27.2% | 2011-11-25 | 1.21 | 514 | 49% | +16.2% | -0.5% | 12% | 1% | 126 / 171 | 13.3 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +26.4% | -26.6% | 2023-02-22 | 1.19 | 514 | 50% | +16.0% | -0.3% | 12% | 1% | 126 / 171 | 13.3 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.8% | -25.7% | 2018-12-24 | 1.14 | 482 | 45% | +11.4% | -2.8% | 11% | 0% | 115 / 156 | 11.3 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.6% | -26.4% | 2018-12-24 | 1.19 | 514 | 49% | +16.2% | -0.5% | 12% | 1% | 126 / 171 | 13.3 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.0% | -31.8% | 2019-03-06 | 1.07 | 514 | 49% | +16.2% | -0.5% | 12% | 1% | 126 / 171 | 13.3 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.0% | -28.6% | 2008-10-09 | 1.12 | 514 | 49% | +16.2% | -0.5% | 12% | 1% | 126 / 171 | 13.3 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +25.2% | -50.4% | 2008-10-09 | 1.03 | 514 | 49% | +16.2% | -0.5% | 12% | 1% | 126 / 171 | 13.3 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +29.8% | -27.7% | 2011-11-25 | 1.32 | 751 | 50% | +17.7% | -0.3% | 12% | 1% | 112 / 156 | 17.6 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +29.4% | -26.1% | 2011-08-22 | 1.30 | 751 | 50% | +17.2% | -0.3% | 12% | 1% | 112 / 156 | 17.6 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +37.0% | -32.7% | 2023-10-27 | 1.37 | 751 | 50% | +17.7% | -0.3% | 12% | 1% | 112 / 156 | 17.6 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +35.5% | -33.2% | 2023-10-27 | 1.32 | 751 | 50% | +17.2% | -0.3% | 12% | 1% | 112 / 156 | 17.6 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +26.9% | -28.1% | 2011-08-22 | 1.18 | 616 | 49% | +15.4% | -0.7% | 12% | 1% | 134 / 176 | 16.3 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.5% | -27.8% | 2011-08-22 | 1.21 | 616 | 49% | +15.4% | -0.7% | 12% | 1% | 134 / 176 | 16.3 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +24.7% | -29.3% | 2011-08-22 | 1.16 | 633 | 46% | +11.8% | -2.2% | 11% | 1% | 119 / 158 | 15.0 | 25 |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.6% | -33.3% | 2011-12-19 | 1.04 | 487 | 46% | +12.2% | -2.3% | 10% | 1% | 117 / 154 | 11.1 | 25 |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.5% | -32.6% | 2011-12-19 | 1.06 | 487 | 46% | +12.2% | -2.3% | 10% | 1% | 117 / 154 | 11.1 | 25 |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -35.7% | 2011-12-19 | 0.97 | 457 | 47% | +10.2% | -2.6% | 9% | 1% | 114 / 149 | 10.2 | 25 |
| Ab10.U75.An30 | month-end | Caution/Exit | drift | storm | +27.6% | -28.3% | 2026-11-20 | 1.19 | 546 | 49% | +18.4% | -0.5% | 14% | 2% | 153 / 196 | 16.1 | 25 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | storm | +26.9% | -26.5% | 2011-08-22 | 1.20 | 546 | 49% | +18.4% | -0.5% | 14% | 2% | 153 / 196 | 16.1 | 25 |
| Ab10.U75.An30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +26.3% | -28.9% | 2018-12-24 | 1.17 | 560 | 48% | +15.5% | -0.7% | 13% | 1% | 123 / 177 | 14.9 | 25 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.7% | -28.0% | 2018-12-24 | 1.19 | 546 | 49% | +18.4% | -0.5% | 14% | 2% | 153 / 196 | 16.1 | 25 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.1% | -33.0% | 2019-03-06 | 1.08 | 546 | 49% | +18.4% | -0.5% | 14% | 2% | 153 / 196 | 16.1 | 25 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | trend half | +23.1% | -29.7% | 2008-10-27 | 1.11 | 546 | 49% | +18.4% | -0.5% | 14% | 2% | 153 / 196 | 16.1 | 25 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | none | +25.2% | -52.4% | 2008-10-27 | 1.01 | 546 | 49% | +18.4% | -0.5% | 14% | 2% | 153 / 196 | 16.1 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily | Caution/Exit | drift | storm | +26.0% | -39.7% | 2026-11-25 | 1.10 | 1056 | 36% | +6.9% | -2.8% | 7% | 0% | 54 / 91 | 14.1 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +25.5% | -38.2% | 2026-11-25 | 1.11 | 1056 | 36% | +6.9% | -2.8% | 7% | 0% | 54 / 91 | 14.1 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.5% | -34.3% | 2026-11-25 | 1.07 | 932 | 37% | +7.0% | -2.5% | 6% | 0% | 70 / 97 | 13.3 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.9% | -31.4% | 2026-11-20 | 1.09 | 605 | 42% | +11.1% | -3.0% | 11% | 0% | 99 / 137 | 12.3 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.2% | -29.8% | 2020-03-12 | 1.13 | 605 | 42% | +11.1% | -3.0% | 11% | 0% | 99 / 137 | 12.3 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.5% | -35.1% | 2020-04-09 | 1.01 | 536 | 41% | +8.9% | -4.0% | 10% | 0% | 97 / 134 | 10.8 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +26.9% | -29.2% | 2026-11-20 | 1.13 | 493 | 48% | +15.4% | -1.1% | 12% | 1% | 121 / 169 | 12.5 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.8% | -27.2% | 2011-11-25 | 1.17 | 493 | 48% | +15.4% | -1.1% | 12% | 1% | 121 / 169 | 12.5 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +26.4% | -28.7% | 2025-04-07 | 1.15 | 493 | 48% | +15.4% | -0.8% | 12% | 1% | 121 / 169 | 12.5 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.9% | -34.2% | 2020-04-09 | 1.03 | 457 | 44% | +10.7% | -2.8% | 11% | 0% | 112 / 155 | 10.7 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.5% | -25.8% | 2018-12-24 | 1.14 | 493 | 48% | +15.4% | -1.1% | 12% | 1% | 121 / 169 | 12.5 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.9% | -31.5% | 2019-10-08 | 1.02 | 493 | 48% | +15.4% | -1.1% | 12% | 1% | 121 / 169 | 12.5 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.4% | -30.0% | 2022-06-13 | 1.06 | 493 | 48% | +15.4% | -1.1% | 12% | 1% | 121 / 169 | 12.5 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.5% | -50.3% | 2008-10-09 | 0.98 | 493 | 48% | +15.4% | -1.1% | 12% | 1% | 121 / 169 | 12.5 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.3% | -27.8% | 2025-04-07 | 1.31 | 720 | 49% | +17.4% | -0.7% | 12% | 1% | 108 / 155 | 16.8 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.1% | -29.3% | 2025-04-07 | 1.30 | 720 | 48% | +17.0% | -0.7% | 12% | 1% | 108 / 155 | 16.8 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +37.8% | -29.4% | 2023-10-27 | 1.36 | 720 | 49% | +17.4% | -0.7% | 12% | 1% | 108 / 155 | 16.8 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +36.6% | -30.7% | 2023-10-27 | 1.33 | 720 | 48% | +17.0% | -0.7% | 12% | 1% | 108 / 155 | 16.8 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.7% | -30.1% | 2026-11-20 | 1.18 | 589 | 49% | +15.5% | -0.8% | 12% | 1% | 132 / 174 | 15.4 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.0% | -27.9% | 2025-04-07 | 1.20 | 589 | 49% | +15.5% | -0.8% | 12% | 1% | 132 / 174 | 15.4 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.3% | -29.8% | 2025-04-07 | 1.15 | 601 | 47% | +11.6% | -2.0% | 11% | 0% | 119 / 157 | 14.2 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.8% | -34.1% | 2026-12-14 | 1.04 | 471 | 46% | +12.4% | -2.1% | 10% | 1% | 118 / 155 | 10.7 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.5% | -32.6% | 2011-12-19 | 1.04 | 471 | 46% | +12.4% | -2.1% | 10% | 1% | 118 / 155 | 10.7 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.6% | -35.7% | 2011-12-19 | 0.93 | 445 | 47% | +10.0% | -2.3% | 10% | 1% | 117 / 149 | 9.9 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | drift | storm | +29.2% | -29.1% | 2025-04-07 | 1.20 | 515 | 49% | +18.8% | -0.3% | 14% | 2% | 152 / 197 | 15.2 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +28.3% | -27.1% | 2025-04-07 | 1.21 | 515 | 49% | +18.8% | -0.3% | 14% | 2% | 152 / 197 | 15.2 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.0% | -28.4% | 2025-04-07 | 1.19 | 528 | 48% | +15.8% | -0.5% | 13% | 1% | 124 / 178 | 14.1 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.8% | -27.2% | 2018-12-24 | 1.19 | 515 | 49% | +18.8% | -0.3% | 14% | 2% | 152 / 197 | 15.2 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.0% | -32.4% | 2019-03-06 | 1.07 | 515 | 49% | +18.8% | -0.3% | 14% | 2% | 152 / 197 | 15.2 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +24.3% | -29.7% | 2008-10-27 | 1.12 | 515 | 49% | +18.8% | -0.3% | 14% | 2% | 152 / 197 | 15.2 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +26.7% | -52.4% | 2008-10-27 | 1.04 | 515 | 49% | +18.8% | -0.3% | 14% | 2% | 152 / 197 | 15.2 | 24 |
| Db10x5.Q100x50.U75x100.Dn30 | daily | Caution/Exit | drift | storm | +24.3% | -40.4% | 2026-11-20 | 1.08 | 1122 | 35% | +6.8% | -2.8% | 6% | 0% | 53 / 92 | 15.1 | 25 |
| Db10x5.Q100x50.U75x100.Dn30 | daily | Caution/Exit | monthly EW | storm | +23.8% | -38.5% | 2026-11-20 | 1.09 | 1122 | 35% | +6.8% | -2.8% | 6% | 0% | 53 / 92 | 15.1 | 25 |
| Db10x5.Q100x50.U75x100.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +22.2% | -37.4% | 2026-11-20 | 1.03 | 998 | 37% | +6.8% | -2.5% | 6% | 0% | 69 / 97 | 14.3 | 25 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.4% | -28.7% | 2011-12-21 | 1.12 | 636 | 43% | +11.6% | -2.8% | 11% | 0% | 99 / 140 | 13.2 | 25 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.7% | -28.0% | 2011-08-22 | 1.16 | 636 | 43% | +11.6% | -2.8% | 11% | 0% | 99 / 140 | 13.2 | 25 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +21.8% | -29.5% | 2020-04-09 | 1.03 | 570 | 41% | +9.1% | -3.5% | 9% | 0% | 98 / 136 | 11.7 | 25 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +25.6% | -28.4% | 2011-08-22 | 1.12 | 523 | 48% | +15.4% | -0.8% | 12% | 1% | 125 / 171 | 13.4 | 25 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +25.5% | -27.6% | 2011-08-22 | 1.16 | 523 | 48% | +15.4% | -0.8% | 12% | 1% | 125 / 171 | 13.4 | 25 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +25.4% | -27.0% | 2025-04-07 | 1.15 | 523 | 49% | +15.3% | -0.5% | 11% | 1% | 125 / 171 | 13.4 | 25 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.0% | -28.0% | 2026-11-20 | 1.04 | 490 | 45% | +10.9% | -2.5% | 10% | 0% | 113 / 157 | 11.6 | 25 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.0% | -26.1% | 2018-12-24 | 1.12 | 523 | 48% | +15.4% | -0.8% | 12% | 1% | 125 / 171 | 13.4 | 25 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +18.2% | -33.2% | 2019-10-08 | 0.99 | 523 | 48% | +15.4% | -0.8% | 12% | 1% | 125 / 171 | 13.4 | 25 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.2% | -36.8% | 2009-07-16 | 1.05 | 523 | 48% | +15.4% | -0.8% | 12% | 1% | 125 / 171 | 13.4 | 25 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +23.3% | -55.2% | 2009-07-16 | 0.98 | 523 | 48% | +15.4% | -0.8% | 12% | 1% | 125 / 171 | 13.4 | 25 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +28.8% | -28.0% | 2011-08-22 | 1.28 | 761 | 49% | +17.1% | -0.6% | 12% | 1% | 110 / 156 | 17.8 | 25 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +28.9% | -27.7% | 2025-04-07 | 1.28 | 761 | 49% | +16.7% | -0.4% | 12% | 1% | 110 / 156 | 17.8 | 25 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +36.4% | -29.7% | 2023-10-27 | 1.35 | 761 | 49% | +17.1% | -0.6% | 12% | 1% | 110 / 156 | 17.8 | 25 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +35.3% | -30.3% | 2023-10-27 | 1.32 | 761 | 49% | +16.7% | -0.4% | 12% | 1% | 110 / 156 | 17.8 | 25 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +26.0% | -29.6% | 2026-11-20 | 1.15 | 627 | 48% | +15.1% | -1.2% | 12% | 1% | 131 / 174 | 16.3 | 25 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +25.4% | -27.8% | 2011-11-25 | 1.17 | 627 | 48% | +15.1% | -1.2% | 12% | 1% | 131 / 174 | 16.3 | 25 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +23.1% | -29.1% | 2011-08-22 | 1.10 | 641 | 46% | +11.4% | -2.0% | 11% | 0% | 118 / 158 | 15.2 | 25 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.1% | -34.0% | 2026-12-14 | 1.00 | 493 | 46% | +12.1% | -2.3% | 9% | 1% | 117 / 154 | 11.2 | 25 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +23.8% | -32.6% | 2011-12-19 | 1.01 | 493 | 46% | +12.1% | -2.3% | 9% | 1% | 117 / 154 | 11.2 | 25 |
| Db10x5.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +22.2% | -35.7% | 2011-12-19 | 0.92 | 467 | 46% | +9.8% | -2.5% | 9% | 1% | 115 / 150 | 10.4 | 25 |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | drift | storm | +27.3% | -30.4% | 2026-11-20 | 1.18 | 558 | 48% | +18.1% | -0.5% | 14% | 2% | 151 / 196 | 16.3 | 25 |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm | +26.5% | -28.0% | 2026-11-20 | 1.19 | 558 | 48% | +18.1% | -0.5% | 14% | 2% | 151 / 196 | 16.3 | 25 |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -28.8% | 2026-11-20 | 1.15 | 568 | 47% | +15.4% | -0.7% | 12% | 1% | 124 / 178 | 15.1 | 25 |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.1% | -27.1% | 2018-12-24 | 1.16 | 558 | 48% | +18.1% | -0.5% | 14% | 2% | 151 / 196 | 16.3 | 25 |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.5% | -32.3% | 2019-03-06 | 1.04 | 558 | 48% | +18.1% | -0.5% | 14% | 2% | 151 / 196 | 16.3 | 25 |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +22.3% | -34.2% | 2009-07-16 | 1.08 | 558 | 48% | +18.1% | -0.5% | 14% | 2% | 151 / 196 | 16.3 | 25 |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | none | +24.3% | -56.8% | 2008-10-27 | 0.99 | 558 | 48% | +18.1% | -0.5% | 14% | 2% | 151 / 196 | 16.3 | 25 |
| Db10x3.Q100x33.U75x100.Dn30 | daily | Caution/Exit | drift | storm | +25.1% | -39.7% | 2026-11-25 | 1.09 | 1087 | 35% | +6.8% | -2.8% | 6% | 0% | 51 / 91 | 14.5 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily | Caution/Exit | monthly EW | storm | +24.6% | -38.1% | 2026-11-25 | 1.09 | 1087 | 35% | +6.8% | -2.8% | 6% | 0% | 51 / 91 | 14.5 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.7% | -34.3% | 2026-11-25 | 1.06 | 960 | 37% | +6.8% | -2.6% | 6% | 0% | 69 / 97 | 13.7 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.6% | -31.4% | 2026-11-20 | 1.10 | 615 | 42% | +11.4% | -2.9% | 11% | 0% | 99 / 139 | 12.6 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.8% | -28.7% | 2026-11-20 | 1.14 | 615 | 42% | +11.4% | -2.9% | 11% | 0% | 99 / 139 | 12.6 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.3% | -29.3% | 2020-04-09 | 1.03 | 544 | 41% | +9.0% | -3.5% | 9% | 0% | 98 / 136 | 11.1 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +26.2% | -29.0% | 2026-11-20 | 1.12 | 501 | 48% | +15.4% | -0.8% | 12% | 1% | 125 / 170 | 12.8 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.1% | -27.2% | 2011-11-25 | 1.16 | 501 | 48% | +15.4% | -0.8% | 12% | 1% | 125 / 170 | 12.8 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +25.9% | -27.2% | 2025-04-07 | 1.15 | 501 | 49% | +15.4% | -0.5% | 11% | 1% | 125 / 170 | 12.8 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.8% | -28.6% | 2026-11-20 | 1.05 | 466 | 45% | +10.8% | -2.2% | 10% | 0% | 114 / 156 | 11.0 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.7% | -26.1% | 2018-12-24 | 1.13 | 501 | 48% | +15.4% | -0.8% | 12% | 1% | 125 / 170 | 12.8 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.1% | -32.4% | 2019-10-08 | 1.01 | 501 | 48% | +15.4% | -0.8% | 12% | 1% | 125 / 170 | 12.8 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.7% | -29.6% | 2022-06-13 | 1.05 | 501 | 48% | +15.4% | -0.8% | 12% | 1% | 125 / 170 | 12.8 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +23.9% | -50.0% | 2008-10-09 | 0.99 | 501 | 48% | +15.4% | -0.8% | 12% | 1% | 125 / 170 | 12.8 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.0% | -27.7% | 2011-11-25 | 1.31 | 727 | 49% | +17.6% | -0.6% | 12% | 1% | 112 / 157 | 17.2 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +29.9% | -27.8% | 2025-04-07 | 1.30 | 727 | 49% | +17.2% | -0.3% | 12% | 1% | 112 / 157 | 17.2 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +37.6% | -28.4% | 2023-10-27 | 1.37 | 727 | 49% | +17.6% | -0.6% | 12% | 1% | 112 / 157 | 17.2 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +36.4% | -29.7% | 2023-10-27 | 1.33 | 727 | 49% | +17.2% | -0.3% | 12% | 1% | 112 / 157 | 17.2 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +26.8% | -30.1% | 2026-11-20 | 1.16 | 600 | 48% | +15.3% | -0.9% | 12% | 2% | 132 / 174 | 15.7 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.1% | -27.8% | 2011-08-22 | 1.18 | 600 | 48% | +15.3% | -0.9% | 12% | 2% | 132 / 174 | 15.7 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +24.3% | -29.3% | 2011-08-22 | 1.12 | 614 | 46% | +11.5% | -2.0% | 11% | 0% | 118 / 157 | 14.5 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.3% | -34.2% | 2026-12-14 | 1.03 | 484 | 46% | +12.2% | -2.2% | 10% | 1% | 118 / 154 | 11.0 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.9% | -32.6% | 2011-12-19 | 1.03 | 484 | 46% | +12.2% | -2.2% | 10% | 1% | 118 / 154 | 11.0 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.1% | -35.7% | 2011-12-19 | 0.92 | 456 | 46% | +10.0% | -2.4% | 9% | 1% | 116 / 150 | 10.1 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | Caution/Exit | drift | storm | +28.2% | -29.0% | 2026-11-20 | 1.19 | 534 | 48% | +18.6% | -0.6% | 14% | 2% | 151 / 197 | 15.7 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm | +27.3% | -26.7% | 2026-11-20 | 1.20 | 534 | 48% | +18.6% | -0.6% | 14% | 2% | 151 / 197 | 15.7 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +26.5% | -28.3% | 2018-12-24 | 1.16 | 544 | 47% | +15.6% | -0.9% | 13% | 1% | 124 / 178 | 14.5 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.9% | -27.5% | 2018-12-24 | 1.17 | 534 | 48% | +18.6% | -0.6% | 14% | 2% | 151 / 197 | 15.7 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.2% | -32.8% | 2019-03-06 | 1.06 | 534 | 48% | +18.6% | -0.6% | 14% | 2% | 151 / 197 | 15.7 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +23.1% | -33.0% | 2008-10-27 | 1.09 | 534 | 48% | +18.6% | -0.6% | 14% | 2% | 151 / 197 | 15.7 | 24 |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | none | +25.1% | -56.6% | 2008-10-27 | 1.00 | 534 | 48% | +18.6% | -0.6% | 14% | 2% | 151 / 197 | 15.7 | 24 |
| Db8.Q75.Dn30 | daily | Caution/Exit | drift | storm | +24.9% | -36.1% | 2026-11-25 | 1.14 | 1174 | 36% | +7.4% | -2.8% | 7% | 0% | 54 / 92 | 15.9 | 27 |
| Db8.Q75.Dn30 | daily | Caution/Exit | monthly EW | storm | +24.2% | -33.5% | 2026-11-25 | 1.14 | 1174 | 36% | +7.4% | -2.8% | 7% | 0% | 54 / 92 | 15.9 | 27 |
| Db8.Q75.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -35.6% | 2011-10-04 | 1.12 | 1026 | 38% | +7.8% | -2.5% | 7% | 0% | 70 / 100 | 15.2 | 27 |
| Db8.Q75.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.2% | -33.2% | 2023-03-13 | 1.21 | 672 | 44% | +13.5% | -2.4% | 11% | 0% | 99 / 141 | 13.9 | 27 |
| Db8.Q75.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.7% | -32.6% | 2023-03-13 | 1.23 | 672 | 44% | +13.5% | -2.4% | 11% | 0% | 99 / 141 | 13.9 | 27 |
| Db8.Q75.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.1% | -32.9% | 2023-03-13 | 1.14 | 599 | 43% | +10.5% | -3.0% | 10% | 0% | 99 / 139 | 12.5 | 27 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.1% | -30.2% | 2011-10-03 | 1.21 | 559 | 48% | +16.6% | -0.9% | 13% | 2% | 127 / 172 | 14.2 | 27 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.7% | -30.3% | 2011-10-03 | 1.24 | 559 | 48% | +16.6% | -0.9% | 13% | 2% | 127 / 172 | 14.2 | 27 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +25.4% | -31.6% | 2023-03-13 | 1.18 | 559 | 48% | +16.5% | -1.2% | 13% | 2% | 127 / 172 | 14.2 | 27 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.7% | -30.9% | 2023-10-26 | 1.12 | 522 | 45% | +12.2% | -2.4% | 11% | 1% | 119 / 160 | 12.5 | 27 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.4% | -28.3% | 2023-02-24 | 1.21 | 559 | 48% | +16.6% | -0.9% | 13% | 2% | 127 / 172 | 14.2 | 27 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.8% | -32.7% | 2019-10-02 | 1.09 | 559 | 48% | +16.6% | -0.9% | 13% | 2% | 127 / 172 | 14.2 | 27 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.6% | -35.0% | 2009-06-22 | 1.12 | 559 | 48% | +16.6% | -0.9% | 13% | 2% | 127 / 172 | 14.2 | 27 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.3% | -57.3% | 2009-06-22 | 1.02 | 559 | 48% | +16.6% | -0.9% | 13% | 2% | 127 / 172 | 14.2 | 27 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +29.7% | -30.9% | 2011-10-03 | 1.36 | 810 | 49% | +17.8% | -0.6% | 12% | 1% | 113 / 158 | 19.0 | 27 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +28.9% | -28.3% | 2025-04-07 | 1.32 | 810 | 49% | +17.4% | -0.7% | 13% | 1% | 113 / 158 | 19.0 | 27 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +37.1% | -30.9% | 2011-10-03 | 1.40 | 810 | 49% | +17.8% | -0.6% | 12% | 1% | 113 / 158 | 19.0 | 27 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +35.4% | -28.7% | 2010-05-20 | 1.35 | 810 | 49% | +17.4% | -0.7% | 13% | 1% | 113 / 158 | 19.0 | 27 |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.2% | -30.6% | 2011-10-03 | 1.21 | 677 | 47% | +15.9% | -1.7% | 12% | 2% | 132 / 173 | 17.3 | 27 |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.1% | -31.0% | 2011-10-03 | 1.23 | 677 | 47% | +15.9% | -1.7% | 12% | 2% | 132 / 173 | 17.3 | 27 |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +24.3% | -35.8% | 2011-10-04 | 1.16 | 681 | 46% | +12.8% | -2.2% | 11% | 1% | 123 / 160 | 16.1 | 27 |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.6% | -32.9% | 2023-03-13 | 1.06 | 527 | 47% | +13.4% | -1.7% | 10% | 1% | 118 / 156 | 12.2 | 27 |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.1% | -32.3% | 2023-03-13 | 1.07 | 527 | 47% | +13.4% | -1.7% | 10% | 1% | 118 / 156 | 12.2 | 27 |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.6% | -30.4% | 2023-03-13 | 1.05 | 494 | 48% | +12.1% | -1.0% | 10% | 1% | 118 / 154 | 11.6 | 27 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | drift | storm | +27.6% | -28.5% | 2023-03-13 | 1.22 | 596 | 48% | +18.2% | -1.1% | 13% | 2% | 152 / 192 | 17.1 | 27 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | storm | +26.3% | -27.5% | 2023-03-13 | 1.22 | 596 | 48% | +18.2% | -1.1% | 13% | 2% | 152 / 192 | 17.1 | 27 |
| Db8.Q75.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.0% | -31.2% | 2023-03-13 | 1.22 | 603 | 48% | +16.5% | -0.9% | 12% | 2% | 123 / 176 | 15.8 | 27 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +22.9% | -28.0% | 2018-12-24 | 1.19 | 596 | 48% | +18.2% | -1.1% | 13% | 2% | 152 / 192 | 17.1 | 27 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.3% | -31.1% | 2019-03-06 | 1.06 | 596 | 48% | +18.2% | -1.1% | 13% | 2% | 152 / 192 | 17.1 | 27 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +21.6% | -38.7% | 2009-07-16 | 1.08 | 596 | 48% | +18.2% | -1.1% | 13% | 2% | 152 / 192 | 17.1 | 27 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | none | +23.2% | -60.8% | 2008-10-27 | 0.99 | 596 | 48% | +18.2% | -1.1% | 13% | 2% | 152 / 192 | 17.1 | 27 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit | drift | storm | +27.3% | -40.5% | 2026-11-25 | 1.18 | 1087 | 36% | +7.7% | -2.9% | 7% | 0% | 49 / 91 | 14.4 | 25 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +26.4% | -38.9% | 2026-11-25 | 1.18 | 1087 | 36% | +7.7% | -2.9% | 7% | 0% | 49 / 91 | 14.4 | 25 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.5% | -36.3% | 2026-11-25 | 1.18 | 939 | 38% | +8.2% | -2.5% | 7% | 0% | 70 / 99 | 13.7 | 25 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.2% | -33.6% | 2023-02-22 | 1.24 | 616 | 44% | +13.6% | -2.5% | 12% | 1% | 98 / 139 | 12.6 | 25 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.6% | -32.9% | 2023-02-22 | 1.26 | 616 | 44% | +13.6% | -2.5% | 12% | 1% | 98 / 139 | 12.6 | 25 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.2% | -31.6% | 2023-03-13 | 1.17 | 543 | 43% | +10.7% | -2.9% | 10% | 0% | 99 / 138 | 11.3 | 25 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.7% | -30.0% | 2026-11-20 | 1.22 | 506 | 48% | +16.8% | -1.4% | 13% | 2% | 127 / 170 | 12.7 | 25 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.1% | -28.8% | 2023-02-24 | 1.24 | 506 | 48% | +16.8% | -1.4% | 13% | 2% | 127 / 170 | 12.7 | 25 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +26.9% | -30.4% | 2023-02-22 | 1.19 | 506 | 48% | +16.8% | -1.2% | 13% | 2% | 127 / 170 | 12.7 | 25 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.7% | -29.0% | 2026-11-25 | 1.18 | 472 | 45% | +12.5% | -2.5% | 11% | 1% | 119 / 158 | 11.1 | 25 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.2% | -28.8% | 2023-02-24 | 1.20 | 506 | 48% | +16.8% | -1.4% | 13% | 2% | 127 / 170 | 12.7 | 25 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.1% | -32.3% | 2019-03-06 | 1.06 | 506 | 48% | +16.8% | -1.4% | 13% | 2% | 127 / 170 | 12.7 | 25 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.9% | -36.2% | 2009-07-06 | 1.14 | 506 | 48% | +16.8% | -1.4% | 13% | 2% | 127 / 170 | 12.7 | 25 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +26.8% | -55.4% | 2009-07-06 | 1.08 | 506 | 48% | +16.8% | -1.4% | 13% | 2% | 127 / 170 | 12.7 | 25 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +31.1% | -27.9% | 2025-04-07 | 1.36 | 744 | 49% | +18.5% | -0.7% | 13% | 1% | 117 / 158 | 17.4 | 25 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.3% | -29.0% | 2025-04-07 | 1.32 | 744 | 49% | +18.1% | -0.5% | 13% | 1% | 117 / 158 | 17.4 | 25 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +38.9% | -27.9% | 2025-04-07 | 1.42 | 744 | 49% | +18.5% | -0.7% | 13% | 1% | 117 / 158 | 17.4 | 25 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +37.4% | -29.0% | 2025-04-07 | 1.37 | 744 | 49% | +18.1% | -0.5% | 13% | 1% | 117 / 158 | 17.4 | 25 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.8% | -32.0% | 2026-11-20 | 1.22 | 612 | 47% | +16.2% | -2.2% | 13% | 2% | 130 / 171 | 15.4 | 25 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.6% | -28.3% | 2025-04-07 | 1.22 | 612 | 47% | +16.2% | -2.2% | 13% | 2% | 130 / 171 | 15.4 | 25 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.9% | -29.3% | 2025-04-07 | 1.20 | 617 | 45% | +13.0% | -2.6% | 11% | 1% | 121 / 157 | 14.3 | 25 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +28.1% | -33.8% | 2026-11-23 | 1.12 | 479 | 47% | +14.9% | -1.8% | 11% | 1% | 117 / 156 | 11.0 | 25 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +27.4% | -31.7% | 2023-03-13 | 1.13 | 479 | 47% | +14.9% | -1.8% | 11% | 1% | 117 / 156 | 11.0 | 25 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.9% | -31.6% | 2016-04-05 | 1.11 | 448 | 49% | +12.9% | -0.9% | 11% | 1% | 116 / 153 | 10.4 | 25 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | drift | storm | +30.3% | -29.4% | 2025-04-07 | 1.27 | 531 | 49% | +19.8% | -0.5% | 14% | 2% | 152 / 193 | 15.4 | 25 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +28.8% | -28.3% | 2023-03-13 | 1.26 | 531 | 49% | +19.8% | -0.5% | 14% | 2% | 152 / 193 | 15.4 | 25 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +29.8% | -31.2% | 2023-03-13 | 1.28 | 540 | 48% | +17.8% | -1.0% | 14% | 1% | 123 / 176 | 14.3 | 25 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.2% | -27.5% | 2018-12-24 | 1.24 | 531 | 49% | +19.8% | -0.5% | 14% | 2% | 152 / 193 | 15.4 | 25 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.3% | -30.8% | 2019-03-06 | 1.12 | 531 | 49% | +19.8% | -0.5% | 14% | 2% | 152 / 193 | 15.4 | 25 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +24.2% | -34.0% | 2008-10-27 | 1.15 | 531 | 49% | +19.8% | -0.5% | 14% | 2% | 152 / 193 | 15.4 | 25 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +26.3% | -57.5% | 2008-10-27 | 1.06 | 531 | 49% | +19.8% | -0.5% | 14% | 2% | 152 / 193 | 15.4 | 25 |
| S&P 500 | | | | | +8.7% | -53.9% | 2009-03-09 | 0.52 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db10.U75.Dn30 | Ab10.U75.An30 | Db10x5.Q100x50.U75x50.Dn30 | Db10x5.Q100x50.U75x100.Dn30 | Db10x3.Q100x33.U75x100.Dn30 | Db8.Q75.Dn30 | Db8x4.Q75x50.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -38.5% |
| 2009 | +26.2% | +19.5% | +17.9% | +19.5% | +11.9% | +19.5% | +24.1% | +24.3% | +23.5% |
| 2010 | +37.0% | +49.0% | +49.0% | +49.0% | +40.2% | +42.8% | +32.0% | +35.2% | +12.8% |
| 2011 | -2.7% | -2.9% | -2.9% | -2.9% | -3.5% | -3.9% | -8.7% | -0.4% | -0.0% |
| 2012 | +22.2% | +11.2% | +11.2% | +11.2% | +13.0% | +13.0% | +37.6% | +31.2% | +13.4% |
| 2013 | +44.5% | +52.6% | +52.6% | +52.6% | +49.3% | +50.8% | +55.4% | +62.6% | +29.6% |
| 2014 | +14.1% | +19.5% | +19.4% | +19.5% | +19.2% | +19.5% | +20.7% | +23.0% | +11.4% |
| 2015 | +24.6% | +22.3% | +21.0% | +22.1% | +23.7% | +23.8% | +24.9% | +25.6% | -0.7% |
| 2016 | +7.8% | +2.8% | +11.8% | +2.1% | +6.0% | +2.8% | +9.2% | +13.8% | +9.5% |
| 2017 | +64.3% | +61.3% | +65.5% | +60.0% | +59.8% | +59.1% | +83.7% | +80.5% | +19.4% |
| 2018 | +6.5% | +26.8% | +28.3% | +26.7% | +23.0% | +25.0% | +17.2% | +17.5% | -6.2% |
| 2019 | +51.5% | +42.8% | +42.2% | +30.5% | +27.9% | +29.3% | +44.5% | +47.8% | +28.9% |
| 2020 | +65.2% | +86.1% | +86.3% | +91.3% | +89.7% | +85.0% | +122.2% | +120.7% | +16.3% |
| 2021 | +35.8% | +51.5% | +47.5% | +58.2% | +61.2% | +59.1% | +35.3% | +40.8% | +26.9% |
| 2022 | -16.2% | -15.8% | -15.4% | -15.4% | -15.8% | -15.5% | -16.4% | -16.8% | -19.4% |
| 2023 | +23.5% | +40.8% | +36.1% | +42.6% | +38.8% | +44.2% | +26.0% | +30.4% | +24.2% |
| 2024 | +38.7% | +43.7% | +44.4% | +46.6% | +47.1% | +48.4% | +35.7% | +35.0% | +23.3% |
| 2025 | +29.9% | +24.6% | +26.9% | +28.3% | +29.1% | +28.3% | +19.8% | +20.6% | +16.4% |
| 2026 | +3.9% | +13.6% | +19.9% | +19.3% | +15.2% | +15.3% | +10.7% | +6.4% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db10.U75.Dn30 | Ab10.U75.An30 | Db10x5.Q100x50.U75x50.Dn30 | Db10x5.Q100x50.U75x100.Dn30 | Db10x3.Q100x33.U75x100.Dn30 | Db8.Q75.Dn30 | Db8x4.Q75x50.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -5.8% | -5.6% | -5.6% | -5.6% | -5.4% | -5.9% | -4.2% | -4.1% | -38.5% |
| 2009 | +22.8% | +24.3% | +24.3% | +24.3% | +17.5% | +24.3% | +15.2% | +24.4% | +23.5% |
| 2010 | +34.1% | +46.8% | +46.8% | +46.8% | +42.1% | +40.7% | +39.8% | +38.8% | +12.8% |
| 2011 | -2.0% | -0.9% | -0.9% | -0.9% | -5.0% | -1.7% | +0.4% | +12.8% | -0.0% |
| 2012 | +23.8% | +16.3% | +17.7% | +16.3% | +17.3% | +16.8% | +34.1% | +30.2% | +13.4% |
| 2013 | +46.8% | +65.8% | +65.8% | +65.8% | +63.5% | +65.3% | +52.0% | +56.8% | +29.6% |
| 2014 | +17.8% | +19.8% | +19.8% | +19.8% | +17.7% | +19.8% | +16.5% | +18.3% | +11.4% |
| 2015 | +23.4% | +20.2% | +19.5% | +19.6% | +20.9% | +20.8% | +21.6% | +21.6% | -0.7% |
| 2016 | +1.7% | +10.7% | +10.4% | +12.5% | +12.3% | +10.7% | +11.8% | +12.2% | +9.5% |
| 2017 | +59.0% | +59.9% | +61.0% | +57.3% | +59.2% | +58.9% | +77.0% | +78.1% | +19.4% |
| 2018 | +5.0% | +22.0% | +23.4% | +23.6% | +20.0% | +21.4% | +15.6% | +15.0% | -6.2% |
| 2019 | +55.7% | +52.1% | +53.3% | +43.9% | +45.3% | +42.8% | +53.0% | +56.9% | +28.9% |
| 2020 | +74.7% | +87.9% | +82.2% | +93.5% | +92.4% | +89.9% | +106.4% | +106.8% | +16.3% |
| 2021 | +27.7% | +39.0% | +37.2% | +39.1% | +43.5% | +41.9% | +30.6% | +33.3% | +26.9% |
| 2022 | -16.2% | -15.7% | -16.3% | -15.5% | -15.8% | -15.5% | -16.8% | -17.3% | -19.4% |
| 2023 | +22.3% | +45.1% | +41.1% | +46.1% | +40.9% | +45.4% | +30.5% | +30.9% | +24.2% |
| 2024 | +44.5% | +47.2% | +46.2% | +48.7% | +48.8% | +48.7% | +44.0% | +54.6% | +23.3% |
| 2025 | +31.7% | +27.0% | +28.9% | +36.2% | +31.8% | +31.8% | +26.5% | +30.3% | +16.4% |
| 2026 | +6.4% | +3.3% | +3.8% | +15.0% | +6.7% | +10.0% | +1.0% | +3.3% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db10.U75.Dn30 | Ab10.U75.An30 | Db10x5.Q100x50.U75x50.Dn30 | Db10x5.Q100x50.U75x100.Dn30 | Db10x3.Q100x33.U75x100.Dn30 | Db8.Q75.Dn30 | Db8x4.Q75x50.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -38.5% |
| 2009 | +25.8% | +19.7% | +18.2% | +19.7% | +12.0% | +19.7% | +24.1% | +24.4% | +23.5% |
| 2010 | +37.5% | +48.8% | +48.8% | +48.8% | +39.7% | +42.7% | +31.6% | +35.0% | +12.8% |
| 2011 | -3.1% | -4.1% | -4.1% | -4.1% | -4.5% | -4.9% | -8.7% | -0.3% | -0.0% |
| 2012 | +22.4% | +11.3% | +11.3% | +11.3% | +13.1% | +13.1% | +37.9% | +31.9% | +13.4% |
| 2013 | +46.6% | +53.7% | +53.7% | +53.7% | +50.4% | +51.8% | +60.1% | +67.8% | +29.6% |
| 2014 | +18.5% | +27.8% | +27.6% | +27.8% | +27.1% | +27.8% | +28.9% | +33.1% | +11.4% |
| 2015 | +25.8% | +23.7% | +22.5% | +23.6% | +25.2% | +25.3% | +27.8% | +28.8% | -0.7% |
| 2016 | +5.7% | +0.9% | +9.7% | -0.0% | +4.4% | +1.0% | +7.2% | +11.5% | +9.5% |
| 2017 | +65.7% | +62.1% | +68.6% | +61.0% | +60.7% | +60.2% | +84.0% | +80.9% | +19.4% |
| 2018 | +6.6% | +27.7% | +28.2% | +28.0% | +24.4% | +26.4% | +18.4% | +19.2% | -6.2% |
| 2019 | +50.9% | +43.2% | +42.5% | +28.5% | +26.1% | +27.6% | +43.0% | +46.1% | +28.9% |
| 2020 | +69.7% | +92.3% | +91.2% | +97.9% | +95.8% | +91.1% | +130.4% | +128.4% | +16.3% |
| 2021 | +36.1% | +50.4% | +46.6% | +57.6% | +59.1% | +57.7% | +34.6% | +39.3% | +26.9% |
| 2022 | -16.3% | -16.1% | -15.7% | -15.7% | -15.9% | -15.7% | -16.8% | -17.3% | -19.4% |
| 2023 | +21.9% | +40.0% | +35.5% | +41.4% | +37.5% | +42.7% | +24.3% | +28.2% | +24.2% |
| 2024 | +40.0% | +39.8% | +40.5% | +42.4% | +42.7% | +44.2% | +34.4% | +34.0% | +23.3% |
| 2025 | +28.3% | +21.8% | +24.4% | +26.3% | +27.0% | +26.3% | +17.1% | +18.2% | +16.4% |
| 2026 | +2.5% | +12.5% | +18.6% | +17.4% | +13.9% | +14.1% | +9.9% | +6.3% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +17.3% | +61.8% | +110.3% | +19.5% | +59.8% |  | +53.7% |
| G15.Q75.G67 | daily | monthly EW | storm | +17.5% | +62.5% | +107.2% | +21.0% | +57.9% |  | +53.2% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +23.0% | +55.2% | +117.3% | +22.3% | +54.5% |  | +54.5% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +23.2% | +57.1% | +113.4% | +22.7% | +54.0% |  | +54.1% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +22.3% | +62.4% | +110.8% | +22.9% | +54.5% |  | +54.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +22.6% | +62.9% | +106.3% | +24.5% | +54.3% |  | +54.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +13.5% | +59.8% | +105.0% | +24.6% | +52.9% |  | +51.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +24.2% | +68.6% | +101.5% | +25.7% | +50.0% |  | +54.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +24.2% | +68.3% | +106.9% | +25.5% | +50.7% |  | +55.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +22.3% | +60.3% | +106.4% | +22.8% | +48.0% |  | +52.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +22.5% | +63.1% | +111.2% | +25.5% | +54.3% |  | +55.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +22.4% | +65.5% | +121.4% | +23.9% | +59.5% |  | +58.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +22.4% | +64.7% | +117.2% | +23.5% | +57.6% |  | +57.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +23.0% | +66.6% | +119.8% | +24.3% | +52.8% |  | +57.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +21.4% | +42.8% | +82.1% | +21.0% | +38.3% |  | +41.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +20.3% | +24.7% | +60.2% | +17.6% | +23.5% |  | +29.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +23.7% | +47.3% | +93.2% | +24.2% | +42.9% |  | +46.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +26.6% | +73.0% | +131.5% | +34.1% | +64.5% |  | +65.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +20.6% | +33.1% | +66.2% | +19.8% | +30.8% |  | +34.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +22.1% | +39.0% | +81.4% | +27.6% | +29.0% |  | +39.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +24.6% | +33.1% | +62.8% | +20.8% | +30.8% |  | +34.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +22.6% | +38.2% | +77.9% | +18.6% | +27.4% |  | +36.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +47.7% | +106.6% | +170.4% | +23.7% | +86.2% |  | +86.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +31.0% | +77.6% | +122.8% | +22.0% | +63.7% |  | +63.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +24.8% | +77.5% | +122.3% | +23.0% | +55.6% |  | +60.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +22.6% | +62.4% | +91.2% | +24.5% | +51.9% |  | +50.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +22.6% | +64.0% | +104.0% | +24.5% | +56.7% |  | +54.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +22.6% | +90.5% | +135.7% | +24.5% | +77.9% |  | +70.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +22.6% | +65.4% | +117.2% | +24.5% | +61.7% |  | +58.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +22.6% | +92.1% | +150.3% | +24.5% | +83.2% |  | +74.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +22.6% | +94.7% | +154.4% | +24.5% | +84.7% |  | +76.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +22.6% | +68.6% | +119.7% | +24.5% | +52.6% |  | +57.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +22.6% | +97.4% | +148.2% | +24.5% | +71.1% |  | +72.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +22.6% | +97.7% | +166.0% | +24.5% | +71.4% |  | +76.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +22.6% | +101.7% | +169.1% | +24.5% | +77.3% |  | +79.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +37.1% | +62.9% | +106.3% | +23.8% | +54.3% |  | +56.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +37.1% | +106.6% | +170.4% | +23.8% | +86.2% |  | +84.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +22.6% | +106.6% | +170.4% | +24.5% | +86.2% |  | +82.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +47.7% | +62.9% | +106.3% | +23.7% | +54.3% |  | +59.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +47.7% | +62.9% | +106.3% | +48.6% | +54.3% |  | +64.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +19.3% | +62.9% | +106.3% | +19.9% | +54.3% |  | +52.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +47.7% | +62.9% | +106.3% | +23.7% | +54.3% |  | +59.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +47.7% | +62.9% | +106.3% | +46.1% | +54.3% |  | +63.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +42.5% | +62.9% | +106.3% | +24.5% | +54.3% |  | +58.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +42.5% | +106.6% | +170.4% | +24.5% | +86.2% |  | +86.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +42.5% | +106.6% | +170.4% | +49.7% | +86.2% |  | +91.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +18.4% | +106.6% | +170.4% | +24.0% | +86.2% |  | +81.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +42.5% | +106.6% | +170.4% | +24.5% | +86.2% |  | +86.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +42.5% | +106.6% | +170.4% | +47.1% | +86.2% |  | +90.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +36.8% | +62.6% | +119.5% | +43.2% | +82.6% |  | +68.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +39.2% | +70.8% | +141.2% | +47.2% | +86.2% |  | +76.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +41.8% | +84.5% | +153.8% | +47.1% | +86.2% |  | +82.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +43.9% | +93.7% | +166.3% | +47.1% | +86.2% |  | +87.5% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +24.0% | +58.4% | +109.8% | +20.6% | +65.9% |  | +55.7% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +24.3% | +58.5% | +105.5% | +22.9% | +63.0% |  | +54.8% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +28.4% | +68.3% | +131.2% | +32.2% | +74.1% |  | +66.8% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +46.8% | +98.4% | +166.7% | +38.9% | +95.7% |  | +89.3% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +22.0% | +58.8% | +124.6% | +15.7% | +66.7% |  | +57.6% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +22.2% | +59.3% | +122.4% | +15.9% | +61.9% |  | +56.3% |
| G15.Q75.G67 | month-end | drift | storm | +18.8% | +64.4% | +126.6% | +21.3% | +60.7% |  | +58.4% |
| G15.Q75.G67 | month-end | monthly EW | storm | +18.9% | +64.6% | +119.0% | +23.2% | +56.5% |  | +56.4% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +17.8% | +42.4% | +89.5% | +19.3% | +40.2% |  | +41.8% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +16.7% | +22.8% | +63.3% | +15.4% | +25.2% |  | +28.7% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +17.8% | +45.9% | +103.6% | +24.8% | +44.7% |  | +47.4% |
| G15.Q75.G67 | month-end | monthly EW | none | +18.9% | +72.4% | +151.8% | +33.1% | +66.7% |  | +68.6% |
| Db10.U75.Dn30 | daily | drift | storm | +27.2% | +61.3% | +142.0% | +40.3% | +49.2% |  | +64.0% |
| Db10.U75.Dn30 | daily | monthly EW | storm | +26.6% | +62.2% | +136.9% | +40.7% | +47.7% |  | +62.8% |
| Db10.U75.Dn30 | daily, 3-day confirmation | drift | storm | +25.8% | +50.5% | +142.2% | +38.8% | +40.7% |  | +59.6% |
| Db10.U75.Dn30 | daily, 3-day confirmation | monthly EW | storm | +25.5% | +49.9% | +136.6% | +36.6% | +40.2% |  | +57.8% |
| Db10.U75.Dn30 | daily, 5-day confirmation | drift | storm | +11.1% | +54.5% | +141.3% | +41.6% | +43.3% |  | +58.4% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | storm | +11.0% | +53.9% | +136.5% | +42.4% | +43.3% |  | +57.4% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +7.9% | +51.6% | +130.6% | +43.9% | +42.6% |  | +55.3% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +11.0% | +34.1% | +102.6% | +36.2% | +28.6% |  | +42.5% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +11.0% | +16.4% | +72.7% | +30.1% | +15.1% |  | +29.0% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +11.0% | +38.3% | +114.2% | +39.4% | +32.6% |  | +47.1% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | none | +11.0% | +63.1% | +163.1% | +53.4% | +52.2% |  | +68.6% |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | drift | storm | +17.3% | +56.5% | +135.2% | +42.8% | +60.1% |  | +62.4% |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +17.1% | +55.3% | +129.9% | +45.0% | +55.0% |  | +60.5% |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +23.8% | +57.7% | +146.6% | +28.1% | +45.5% |  | +60.3% |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +23.7% | +55.9% | +143.7% | +28.0% | +44.1% |  | +59.1% |
| Db10.U75.Dn30 | month-end | drift | storm | +15.0% | +62.9% | +140.5% | +45.1% | +56.2% |  | +63.9% |
| Db10.U75.Dn30 | month-end | monthly EW | storm | +14.8% | +61.9% | +131.0% | +46.6% | +50.2% |  | +60.9% |
| Db10.U75.Dn30 | month-end | monthly EW | storm + trend half | +14.8% | +40.9% | +99.7% | +40.4% | +35.4% |  | +46.2% |
| Db10.U75.Dn30 | month-end | monthly EW | storm + trend out | +14.8% | +22.1% | +72.0% | +34.2% | +21.8% |  | +33.0% |
| Db10.U75.Dn30 | month-end | monthly EW | trend half | +14.8% | +44.6% | +113.7% | +47.1% | +39.8% |  | +52.0% |
| Db10.U75.Dn30 | month-end | monthly EW | none | +14.8% | +70.2% | +163.2% | +57.5% | +60.0% |  | +73.1% |
| Ab10.U75.An30 | daily | drift | storm | +25.5% | +58.0% | +134.9% | +34.6% | +57.1% |  | +62.0% |
| Ab10.U75.An30 | daily | monthly EW | storm | +24.8% | +58.7% | +130.4% | +34.4% | +53.8% |  | +60.4% |
| Ab10.U75.An30 | daily, 3-day confirmation | drift | storm | +25.3% | +46.9% | +138.5% | +33.4% | +51.6% |  | +59.1% |
| Ab10.U75.An30 | daily, 3-day confirmation | monthly EW | storm | +25.0% | +46.2% | +134.6% | +31.2% | +49.4% |  | +57.3% |
| Ab10.U75.An30 | daily, 5-day confirmation | drift | storm | +9.7% | +53.5% | +136.5% | +37.1% | +51.5% |  | +57.7% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm | +9.5% | +52.9% | +132.3% | +37.7% | +50.4% |  | +56.6% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +6.1% | +51.1% | +125.8% | +37.8% | +49.3% |  | +54.0% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm + trend half | +9.5% | +33.9% | +99.0% | +32.7% | +35.3% |  | +42.1% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm + trend out | +9.5% | +16.8% | +69.6% | +27.7% | +21.1% |  | +28.9% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | trend half | +9.5% | +38.1% | +110.4% | +34.4% | +39.4% |  | +46.3% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | none | +9.5% | +62.1% | +158.5% | +45.3% | +59.5% |  | +67.0% |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | drift | storm | +16.0% | +55.9% | +128.8% | +39.6% | +59.5% |  | +60.0% |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | monthly EW | storm | +15.8% | +54.7% | +124.2% | +41.3% | +57.2% |  | +58.6% |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +21.4% | +58.4% | +149.1% | +24.6% | +65.6% |  | +63.8% |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +20.9% | +56.7% | +146.3% | +24.7% | +62.9% |  | +62.3% |
| Ab10.U75.An30 | month-end | drift | storm | +15.0% | +63.7% | +133.5% | +41.5% | +59.2% |  | +62.6% |
| Ab10.U75.An30 | month-end | monthly EW | storm | +14.8% | +62.9% | +124.4% | +42.5% | +54.2% |  | +59.8% |
| Ab10.U75.An30 | month-end | monthly EW | storm + trend half | +14.8% | +41.7% | +94.2% | +37.5% | +39.2% |  | +45.5% |
| Ab10.U75.An30 | month-end | monthly EW | storm + trend out | +14.8% | +22.8% | +67.4% | +32.5% | +25.3% |  | +32.6% |
| Ab10.U75.An30 | month-end | monthly EW | trend half | +14.8% | +45.5% | +108.0% | +42.2% | +44.0% |  | +50.9% |
| Ab10.U75.An30 | month-end | monthly EW | none | +14.8% | +71.2% | +156.2% | +49.9% | +64.8% |  | +71.4% |
| Db10x5.Q100x50.U75x50.Dn30 | daily | drift | storm | +27.2% | +51.8% | +152.2% | +37.9% | +71.1% |  | +68.1% |
| Db10x5.Q100x50.U75x50.Dn30 | daily | monthly EW | storm | +26.6% | +53.4% | +148.8% | +38.6% | +67.4% |  | +67.0% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | drift | storm | +25.8% | +26.7% | +149.1% | +39.2% | +60.2% |  | +60.2% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +25.5% | +28.6% | +143.3% | +37.6% | +57.9% |  | +58.6% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | drift | storm | +11.1% | +38.5% | +145.9% | +42.9% | +61.6% |  | +60.0% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +11.0% | +40.4% | +141.5% | +44.1% | +60.3% |  | +59.5% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +7.9% | +39.1% | +135.3% | +44.4% | +59.7% |  | +57.3% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +11.0% | +22.3% | +106.5% | +38.0% | +43.3% |  | +44.2% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +11.0% | +6.1% | +75.7% | +32.0% | +27.6% |  | +30.5% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +11.0% | +26.1% | +118.3% | +39.4% | +47.6% |  | +48.5% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +11.0% | +48.9% | +168.7% | +52.9% | +69.8% |  | +70.2% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +17.3% | +45.7% | +143.2% | +44.9% | +79.9% |  | +66.2% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +17.1% | +46.2% | +136.9% | +46.8% | +74.9% |  | +64.4% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +23.8% | +43.5% | +150.6% | +26.2% | +72.7% |  | +63.4% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +23.7% | +42.6% | +147.3% | +26.5% | +66.0% |  | +61.2% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | drift | storm | +15.0% | +52.4% | +141.5% | +46.1% | +81.2% |  | +67.2% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | storm | +14.8% | +53.0% | +130.9% | +47.5% | +73.8% |  | +64.0% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | storm + trend half | +14.8% | +33.3% | +98.8% | +40.9% | +54.3% |  | +48.4% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | storm + trend out | +14.8% | +15.6% | +70.5% | +34.4% | +36.4% |  | +34.3% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | trend half | +14.8% | +36.8% | +112.9% | +46.3% | +59.6% |  | +54.1% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | none | +14.8% | +60.8% | +163.6% | +56.4% | +86.0% |  | +76.3% |
| Db10x5.Q100x50.U75x100.Dn30 | daily | drift | storm | +22.5% | +53.8% | +149.9% | +32.0% | +73.5% |  | +66.4% |
| Db10x5.Q100x50.U75x100.Dn30 | daily | monthly EW | storm | +22.0% | +55.2% | +145.9% | +32.0% | +69.0% |  | +64.8% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | drift | storm | +23.1% | +32.5% | +148.4% | +34.0% | +51.8% |  | +57.9% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | monthly EW | storm | +22.9% | +33.5% | +143.5% | +32.5% | +49.5% |  | +56.4% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | drift | storm | +5.1% | +35.8% | +145.2% | +39.0% | +53.5% |  | +55.7% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm | +5.0% | +37.5% | +141.8% | +40.2% | +51.8% |  | +55.3% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +4.9% | +36.1% | +135.7% | +42.4% | +51.7% |  | +54.1% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +3.6% | +19.8% | +106.8% | +33.8% | +35.6% |  | +39.9% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +2.3% | +3.9% | +75.9% | +27.5% | +20.6% |  | +26.1% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +3.6% | +23.5% | +118.6% | +41.5% | +39.5% |  | +45.3% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | none | +5.0% | +45.8% | +169.1% | +55.1% | +60.6% |  | +67.1% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | drift | storm | +8.5% | +49.7% | +142.3% | +39.1% | +73.8% |  | +62.7% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +8.3% | +49.7% | +136.7% | +40.9% | +67.5% |  | +60.6% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +25.2% | +48.6% | +150.8% | +20.2% | +76.8% |  | +64.3% |
| Db10x5.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +25.2% | +47.7% | +147.6% | +20.2% | +70.7% |  | +62.3% |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | drift | storm | +10.4% | +54.1% | +146.7% | +41.4% | +71.9% |  | +64.9% |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm | +10.2% | +54.6% | +137.9% | +42.3% | +64.0% |  | +61.8% |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm + trend half | +8.9% | +34.7% | +104.8% | +36.3% | +45.8% |  | +46.1% |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm + trend out | +7.5% | +16.8% | +75.6% | +30.5% | +29.1% |  | +31.9% |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | monthly EW | trend half | +8.9% | +38.2% | +120.1% | +42.4% | +50.7% |  | +52.0% |
| Db10x5.Q100x50.U75x100.Dn30 | month-end | monthly EW | none | +10.2% | +62.5% | +173.3% | +52.4% | +75.1% |  | +74.7% |
| Db10x3.Q100x33.U75x100.Dn30 | daily | drift | storm | +27.2% | +50.3% | +142.5% | +36.8% | +68.3% |  | +65.0% |
| Db10x3.Q100x33.U75x100.Dn30 | daily | monthly EW | storm | +26.6% | +51.8% | +138.3% | +37.2% | +64.4% |  | +63.7% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 3-day confirmation | drift | storm | +25.8% | +33.5% | +138.9% | +39.4% | +50.2% |  | +57.6% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 3-day confirmation | monthly EW | storm | +25.5% | +34.5% | +133.1% | +37.9% | +48.1% |  | +55.8% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | drift | storm | +11.1% | +37.4% | +138.3% | +44.2% | +52.3% |  | +56.7% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm | +11.0% | +39.0% | +134.4% | +45.6% | +50.7% |  | +56.1% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +7.9% | +37.8% | +128.0% | +47.0% | +50.6% |  | +54.3% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +11.0% | +21.1% | +100.8% | +39.4% | +34.8% |  | +41.4% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +11.0% | +5.0% | +71.2% | +33.2% | +20.1% |  | +28.1% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +11.0% | +24.9% | +112.3% | +40.8% | +38.8% |  | +45.5% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | none | +11.0% | +47.4% | +160.8% | +54.5% | +59.4% |  | +66.6% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation, list join | drift | storm | +17.3% | +45.0% | +138.3% | +43.0% | +71.2% |  | +63.0% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +17.1% | +45.3% | +132.7% | +44.9% | +65.1% |  | +61.0% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +23.8% | +46.4% | +152.7% | +23.4% | +74.9% |  | +64.2% |
| Db10x3.Q100x33.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +23.7% | +45.4% | +149.2% | +23.4% | +68.3% |  | +62.0% |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | drift | storm | +15.0% | +51.1% | +142.9% | +45.7% | +68.7% |  | +64.7% |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | monthly EW | storm | +14.8% | +51.7% | +134.4% | +46.7% | +61.0% |  | +61.7% |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | monthly EW | storm + trend half | +14.8% | +32.1% | +102.0% | +40.5% | +43.2% |  | +46.5% |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | monthly EW | storm + trend out | +14.8% | +14.6% | +73.4% | +34.4% | +26.8% |  | +32.8% |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | monthly EW | trend half | +14.8% | +35.6% | +117.0% | +45.9% | +48.0% |  | +52.3% |
| Db10x3.Q100x33.U75x100.Dn30 | month-end | monthly EW | none | +14.8% | +59.4% | +169.2% | +55.6% | +71.9% |  | +74.2% |
| Db8.Q75.Dn30 | daily | drift | storm | +23.5% | +61.0% | +162.3% | +26.3% | +50.9% |  | +64.8% |
| Db8.Q75.Dn30 | daily | monthly EW | storm | +23.5% | +63.1% | +160.6% | +27.6% | +48.7% |  | +64.7% |
| Db8.Q75.Dn30 | daily, 3-day confirmation | drift | storm | +17.8% | +54.6% | +189.7% | +24.5% | +39.9% |  | +65.3% |
| Db8.Q75.Dn30 | daily, 3-day confirmation | monthly EW | storm | +17.6% | +56.8% | +187.3% | +24.2% | +39.5% |  | +65.1% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | drift | storm | +18.8% | +54.8% | +181.4% | +25.5% | +41.9% |  | +64.5% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | storm | +18.6% | +56.5% | +174.1% | +27.2% | +42.1% |  | +63.7% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +6.6% | +53.2% | +168.0% | +26.1% | +41.0% |  | +59.0% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +16.6% | +36.8% | +132.8% | +22.7% | +26.9% |  | +47.2% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +14.4% | +19.2% | +96.9% | +18.2% | +12.9% |  | +32.3% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +17.5% | +41.5% | +144.6% | +27.9% | +31.1% |  | +52.5% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | none | +19.5% | +66.8% | +201.7% | +38.4% | +51.5% |  | +75.6% |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | drift | storm | +21.4% | +58.0% | +165.4% | +28.4% | +56.6% |  | +66.0% |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +21.3% | +59.1% | +159.0% | +30.8% | +52.1% |  | +64.5% |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +22.7% | +57.8% | +171.2% | +17.9% | +45.1% |  | +62.9% |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +23.2% | +60.5% | +169.4% | +17.6% | +44.8% |  | +63.1% |
| Db8.Q75.Dn30 | month-end | drift | storm | +9.5% | +62.8% | +163.0% | +30.0% | +57.2% |  | +64.5% |
| Db8.Q75.Dn30 | month-end | monthly EW | storm | +9.4% | +63.2% | +151.0% | +31.6% | +52.2% |  | +61.5% |
| Db8.Q75.Dn30 | month-end | monthly EW | storm + trend half | +8.1% | +40.8% | +115.3% | +28.0% | +36.0% |  | +45.6% |
| Db8.Q75.Dn30 | month-end | monthly EW | storm + trend out | +6.7% | +21.1% | +83.8% | +24.4% | +21.2% |  | +31.4% |
| Db8.Q75.Dn30 | month-end | monthly EW | trend half | +8.1% | +44.8% | +127.8% | +33.8% | +40.4% |  | +51.0% |
| Db8.Q75.Dn30 | month-end | monthly EW | none | +9.4% | +72.1% | +180.0% | +41.6% | +62.1% |  | +73.0% |
| Db8x4.Q75x50.Dn30 | daily | drift | storm | +22.4% | +62.3% | +161.2% | +26.4% | +51.1% |  | +64.7% |
| Db8x4.Q75x50.Dn30 | daily | monthly EW | storm | +22.5% | +64.5% | +160.1% | +27.9% | +47.9% |  | +64.6% |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | drift | storm | +16.7% | +57.7% | +180.9% | +27.5% | +41.7% |  | +64.9% |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +16.5% | +59.8% | +178.3% | +27.7% | +41.5% |  | +64.8% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | drift | storm | +15.9% | +58.2% | +172.0% | +29.3% | +41.3% |  | +63.3% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +15.7% | +60.0% | +165.1% | +31.6% | +41.2% |  | +62.7% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +2.0% | +57.4% | +159.0% | +33.2% | +39.7% |  | +58.3% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +13.3% | +40.0% | +125.2% | +26.8% | +25.1% |  | +46.1% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +10.8% | +21.9% | +90.4% | +22.0% | +10.5% |  | +31.1% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +14.1% | +44.7% | +136.6% | +31.8% | +29.0% |  | +51.2% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +16.2% | +70.6% | +191.8% | +43.1% | +49.8% |  | +74.3% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +19.3% | +61.3% | +162.8% | +30.4% | +61.5% |  | +67.1% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +19.2% | +62.5% | +157.0% | +33.2% | +56.1% |  | +65.6% |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +23.6% | +58.1% | +175.2% | +18.2% | +62.0% |  | +67.4% |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +23.7% | +60.0% | +174.3% | +17.9% | +58.4% |  | +66.9% |
| Db8x4.Q75x50.Dn30 | month-end | drift | storm | +16.3% | +67.1% | +159.8% | +30.0% | +67.0% |  | +68.0% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm | +16.2% | +67.4% | +148.0% | +32.0% | +60.6% |  | +64.9% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm + trend half | +16.2% | +44.5% | +112.5% | +27.6% | +42.7% |  | +48.7% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm + trend out | +16.2% | +24.2% | +81.4% | +23.2% | +26.3% |  | +34.2% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | trend half | +16.2% | +48.5% | +124.9% | +32.1% | +47.4% |  | +53.8% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | none | +16.2% | +76.5% | +176.6% | +40.7% | +71.4% |  | +76.3% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -4.4% | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm [executed one close later] | -7.2% | -27.0% | -21.9% | -24.6% | -25.4% | -20.8% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -4.4% | -27.4% | -22.3% | -21.5% | -22.1% | -21.1% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -4.4% | -27.7% | -22.3% | -21.8% | -21.7% | -21.1% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -4.4% | -24.2% | -22.9% | -23.0% | -23.7% | -21.7% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -4.4% | -25.2% | -22.8% | -24.9% | -23.5% | -24.4% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -4.4% | -28.0% | -23.1% | -24.1% | -24.0% | -27.7% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -4.4% | -29.2% | -23.1% | -24.9% | -23.8% | -23.4% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -4.4% | -27.5% | -23.0% | -24.9% | -24.4% | -23.4% |
| G15.Q75.G67 | storm + trend half | -2.2% | -27.4% | -17.8% | -23.1% | -20.5% | -19.5% |
| G15.Q75.G67 | storm + trend out | 0.0% | -28.8% | -12.7% | -23.1% | -17.4% | -17.7% |
| G15.Q75.G67 | trend half | -28.2% | -29.3% | -24.2% | -30.4% | -21.1% | -19.5% |
| G15.Q75.G67 | none | -49.6% | -30.6% | -34.8% | -36.1% | -24.9% | -21.7% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -4.4% | -20.6% | -14.1% | -22.0% | -16.9% | -15.2% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -4.4% | -21.8% | -16.8% | -23.1% | -19.5% | -19.6% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -12.0% | -20.6% | -14.1% | -28.1% | -16.9% | -15.2% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -4.4% | -20.9% | -20.2% | -17.9% | -19.5% | -17.7% |
| G15.Q75.G67 | storm, V-shape 2x all | -4.4% | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -4.4% | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -4.4% | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm + V 1x all | -4.4% | -26.7% | -22.4% | -22.8% | -23.7% | -21.7% |
| G15.Q75.G67 | storm + V 2x top-quartile | -4.4% | -26.7% | -22.4% | -22.8% | -23.7% | -21.7% |
| G15.Q75.G67 | storm + V 2x all | -4.4% | -26.7% | -22.4% | -22.8% | -23.7% | -21.7% |
| G15.Q75.G67 | storm + V 3x top-quartile | -4.4% | -26.7% | -22.4% | -22.8% | -23.7% | -21.7% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -4.4% | -26.7% | -22.4% | -22.8% | -23.7% | -21.7% |
| G15.Q75.G67 | storm + V stop-sized all | -4.4% | -26.7% | -22.4% | -22.8% | -23.7% | -21.7% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -4.4% | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm + V 2x all, index exit | -4.4% | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -4.4% | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -4.4% | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -4.4% | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -4.4% | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm, 2x in V windows | -4.4% | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -4.4% | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -4.4% | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -4.4% | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -4.4% | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -4.4% | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -4.4% | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -4.4% | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -4.4% | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -4.4% | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -4.4% | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -4.4% | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | -4.4% | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | -4.4% | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | -4.4% | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | -4.4% | -26.7% | -22.7% | -23.1% | -23.7% | -21.7% |
| Db10.U75.Dn30 | storm | -4.4% | -23.6% | -22.8% | -23.3% | -22.3% | -22.6% |
| Db10.U75.Dn30 | storm [executed one close later] | -7.2% | -24.4% | -21.6% | -24.2% | -24.5% | -21.3% |
| Db10.U75.Dn30 | storm + trend half | -2.2% | -26.4% | -18.9% | -23.3% | -19.5% | -20.4% |
| Db10.U75.Dn30 | storm + trend out | 0.0% | -30.0% | -14.9% | -23.3% | -16.7% | -19.3% |
| Db10.U75.Dn30 | trend half | -28.6% | -28.2% | -25.7% | -28.6% | -20.2% | -20.4% |
| Db10.U75.Dn30 | none | -50.3% | -27.2% | -35.7% | -32.5% | -23.8% | -22.6% |
| Ab10.U75.An30 | storm | -4.4% | -23.6% | -23.1% | -22.8% | -22.1% | -22.6% |
| Ab10.U75.An30 | storm [executed one close later] | -7.2% | -24.4% | -22.0% | -24.1% | -23.9% | -21.3% |
| Ab10.U75.An30 | storm + trend half | -2.2% | -26.4% | -18.8% | -22.8% | -19.0% | -20.4% |
| Ab10.U75.An30 | storm + trend out | 0.0% | -30.0% | -14.6% | -22.8% | -16.0% | -19.3% |
| Ab10.U75.An30 | trend half | -28.6% | -28.2% | -26.2% | -28.2% | -19.7% | -20.4% |
| Ab10.U75.An30 | none | -50.4% | -27.2% | -36.8% | -32.1% | -23.4% | -22.6% |
| Db10x5.Q100x50.U75x50.Dn30 | storm | -4.4% | -24.0% | -23.1% | -22.4% | -25.2% | -24.8% |
| Db10x5.Q100x50.U75x50.Dn30 | storm [executed one close later] | -7.2% | -25.1% | -21.7% | -22.9% | -26.9% | -23.3% |
| Db10x5.Q100x50.U75x50.Dn30 | storm + trend half | -2.2% | -25.8% | -19.5% | -22.4% | -22.4% | -22.2% |
| Db10x5.Q100x50.U75x50.Dn30 | storm + trend out | 0.0% | -28.3% | -16.0% | -22.4% | -19.7% | -21.0% |
| Db10x5.Q100x50.U75x50.Dn30 | trend half | -28.6% | -27.6% | -25.7% | -29.9% | -22.9% | -22.2% |
| Db10x5.Q100x50.U75x50.Dn30 | none | -50.3% | -27.6% | -34.8% | -35.7% | -26.1% | -24.8% |
| Db10x5.Q100x50.U75x100.Dn30 | storm | -4.4% | -23.2% | -23.1% | -22.4% | -23.5% | -24.4% |
| Db10x5.Q100x50.U75x100.Dn30 | storm [executed one close later] | -7.2% | -24.2% | -21.7% | -23.1% | -25.3% | -23.0% |
| Db10x5.Q100x50.U75x100.Dn30 | storm + trend half | -2.2% | -26.1% | -19.5% | -22.4% | -20.6% | -21.8% |
| Db10x5.Q100x50.U75x100.Dn30 | storm + trend out | 0.0% | -29.6% | -16.0% | -22.4% | -17.8% | -20.4% |
| Db10x5.Q100x50.U75x100.Dn30 | trend half | -31.0% | -27.8% | -25.7% | -29.8% | -21.2% | -21.8% |
| Db10x5.Q100x50.U75x100.Dn30 | none | -53.4% | -26.9% | -34.8% | -35.6% | -24.6% | -24.4% |
| Db10x3.Q100x33.U75x100.Dn30 | storm | -4.4% | -23.2% | -23.1% | -22.3% | -23.5% | -24.8% |
| Db10x3.Q100x33.U75x100.Dn30 | storm [executed one close later] | -7.2% | -24.2% | -21.7% | -22.5% | -25.3% | -23.3% |
| Db10x3.Q100x33.U75x100.Dn30 | storm + trend half | -2.2% | -26.1% | -19.5% | -22.3% | -20.6% | -22.2% |
| Db10x3.Q100x33.U75x100.Dn30 | storm + trend out | 0.0% | -29.6% | -16.0% | -22.3% | -17.8% | -21.0% |
| Db10x3.Q100x33.U75x100.Dn30 | trend half | -28.6% | -27.8% | -25.7% | -29.5% | -21.2% | -22.2% |
| Db10x3.Q100x33.U75x100.Dn30 | none | -50.0% | -26.9% | -34.8% | -35.1% | -24.6% | -24.8% |
| Db8.Q75.Dn30 | storm | -4.4% | -25.7% | -23.5% | -24.2% | -25.2% | -22.6% |
| Db8.Q75.Dn30 | storm [executed one close later] | -7.2% | -27.4% | -22.0% | -27.8% | -26.4% | -21.2% |
| Db8.Q75.Dn30 | storm + trend half | -2.2% | -27.8% | -19.0% | -24.2% | -21.8% | -20.3% |
| Db8.Q75.Dn30 | storm + trend out | 0.0% | -30.7% | -14.5% | -24.2% | -18.5% | -18.3% |
| Db8.Q75.Dn30 | trend half | -33.0% | -29.1% | -24.4% | -28.0% | -22.3% | -20.3% |
| Db8.Q75.Dn30 | none | -56.0% | -28.2% | -33.9% | -31.1% | -26.1% | -22.6% |
| Db8x4.Q75x50.Dn30 | storm | -4.4% | -25.3% | -23.2% | -25.4% | -25.7% | -25.8% |
| Db8x4.Q75x50.Dn30 | storm [executed one close later] | -7.2% | -27.1% | -21.6% | -27.7% | -27.0% | -24.7% |
| Db8x4.Q75x50.Dn30 | storm + trend half | -2.2% | -27.5% | -18.9% | -25.4% | -22.7% | -23.5% |
| Db8x4.Q75x50.Dn30 | storm + trend out | 0.0% | -30.4% | -14.7% | -25.4% | -19.8% | -21.6% |
| Db8x4.Q75x50.Dn30 | trend half | -29.7% | -28.8% | -24.4% | -28.6% | -23.1% | -23.5% |
| Db8x4.Q75x50.Dn30 | none | -51.4% | -27.9% | -33.7% | -31.3% | -26.5% | -25.8% |
| exposure: storm (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.11 | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.52 | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.13 | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.16 | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -48.8% | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +45.0% | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.9% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 53; median capture 24%, median share of time held 37%, median round trips 6, median re-buy price vs the previous exit +25.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| TDG | 2008-01-03 → 2024-11-27 | 16.9 | 6 | 29% | +6968% | +155% | 22% | -63% | -10% | +227% | +24% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 5 | 27% | +6125% | +56% | 11% | -48% | -16% | +67% | +35% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 6 | 40% | +5612% | +663% | 50% | -82% | -19% | +231% | +44% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 9 | 39% | +5097% | +216% | 29% | -85% | -23% | +191% | +21% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 5 | 15% | +5064% | +74% | 14% | -38% | -11% | +38% | +194% |
| MELI | 2010-04-19 → 2025-08-14 | 15.3 | 16 | 37% | +4761% | -1% | -0% | -69% | -28% | +37% | +23% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 12 | 35% | +3999% | +21% | 5% | -59% | -27% | +45% | +18% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 11 | 34% | +3268% | +96% | 19% | -64% | -17% | +97% | +18% |
| DPLM.L | 2009-10-27 → 2026-11-19 | 17.1 | 16 | 40% | +3253% | -10% | -3% | -48% | -19% | +17% | +16% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 5 | 31% | +2777% | +114% | 23% | -66% | -15% | +120% | +87% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 13 | 31% | +2740% | -29% | -10% | -54% | -18% | +42% | +18% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 8 | 22% | +2436% | +49% | 12% | -66% | -22% | +67% | +22% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 2 | 15% | +2059% | -11% | -4% | -73% | -34% | +34% | +2335% |
| HEI | 2012-12-12 → 2025-10-31 | 12.9 | 3 | 12% | +1848% | +33% | 10% | -58% | +2% | +23% | +548% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 48% | +1826% | +69% | 18% | -51% | -19% | +83% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 7% | +1825% | -11% | -4% | -61% | -5% | -0% | +54% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 46% | +1819% | +88% | 21% | -77% | -20% | +71% | +22% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| SIKA.SW | 2009-07-31 → 2023-06-26 | 13.9 | 2 | 16% | +1609% | +99% | 24% | -52% | +2% | +95% | +761% |
| NOW | 2014-08-28 → 2025-07-16 | 10.9 | 11 | 55% | +1524% | +193% | 39% | -51% | -14% | +104% | +19% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 33% | +1506% | +90% | 23% | -33% | -7% | +76% | +9% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 3 | 27% | +1471% | +241% | 45% | -61% | -5% | +149% | +200% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 49% | +1456% | +179% | 37% | -48% | -23% | +105% | +26% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 54% | +1437% | +1249% | 95% | -64% | -10% | +753% | -0% |
| RMS.PA | 2010-11-08 → 2025-07-23 | 14.7 | 16 | 43% | +1406% | +84% | 23% | -46% | -13% | +43% | +12% |
| NOVO-B.CO | 2010-12-30 → 2024-09-24 | 13.7 | 3 | 13% | +1367% | +35% | 11% | -46% | -4% | +36% | +437% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 59; median capture 27%, median share of time held 43%, median round trips 7, median re-buy price vs the previous exit +19.9% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| TDG | 2008-01-03 → 2025-08-21 | 17.6 | 10 | 43% | +7782% | +206% | 26% | -63% | -13% | +255% | +28% |
| NFLX | 2010-02-03 → 2022-01-05 | 11.9 | 7 | 39% | +6313% | +578% | 46% | -82% | -19% | +231% | +35% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 5 | 27% | +6125% | +56% | 11% | -48% | -16% | +67% | +35% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 9 | 39% | +5097% | +225% | 30% | -85% | -23% | +191% | +21% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 8 | 21% | +5064% | +79% | 15% | -38% | -11% | +38% | +14% |
| MELI | 2010-04-19 → 2025-08-14 | 15.3 | 19 | 43% | +4761% | -2% | -0% | -69% | -28% | +37% | +17% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 14 | 38% | +3999% | +13% | 3% | -59% | -27% | +45% | +17% |
| BKNG | 2008-05-30 → 2025-10-02 | 17.3 | 15 | 41% | +3990% | +159% | 26% | -66% | -22% | +67% | +19% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 11 | 34% | +3268% | +96% | 19% | -64% | -17% | +97% | +18% |
| DPLM.L | 2009-10-27 → 2026-11-19 | 17.1 | 18 | 52% | +3253% | +39% | 9% | -48% | -19% | +34% | +18% |
| PANW | 2014-02-07 → 2026-11-12 | 12.8 | 12 | 47% | +2844% | +98% | 20% | -48% | -23% | +105% | +25% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 6 | 34% | +2777% | +95% | 20% | -66% | -15% | +120% | +36% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 14 | 36% | +2740% | -24% | -8% | -54% | -18% | +42% | +20% |
| MPWR | 2015-11-03 → 2026-07-22 | 10.7 | 9 | 63% | +2341% | +432% | 52% | -52% | -19% | +122% | +21% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 2 | 15% | +2059% | -11% | -4% | -73% | -34% | +34% | +2335% |
| HEI | 2012-12-12 → 2026-12-31 | 14.1 | 10 | 46% | +1952% | +294% | 45% | -58% | -14% | +147% | +15% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 48% | +1826% | +69% | 18% | -51% | -19% | +83% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 7% | +1825% | -11% | -4% | -61% | -5% | -0% | +54% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 46% | +1819% | +88% | 21% | -77% | -20% | +71% | +22% |
| SIKA.SW | 2009-07-31 → 2024-10-21 | 15.2 | 4 | 16% | +1758% | +73% | 19% | -52% | -7% | +95% | +16% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| ASML.AS | 2012-02-14 → 2024-07-30 | 12.5 | 7 | 32% | +1577% | +91% | 23% | -56% | -4% | +81% | +36% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 6 | 24% | +1555% | +105% | 25% | -64% | -9% | +55% | +16% |
| NOW | 2014-08-28 → 2025-07-16 | 10.9 | 11 | 55% | +1524% | +193% | 39% | -51% | -14% | +104% | +19% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 5 | 36% | +1506% | +70% | 19% | -33% | -11% | +76% | +13% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 3 | 27% | +1471% | +241% | 45% | -61% | -5% | +149% | +200% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 54% | +1437% | +1249% | 95% | -64% | -10% | +753% | -0% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 67; median capture 41%, median share of time held 52%, median round trips 4, median re-buy price vs the previous exit +43.0% (100% of re-entries above the exit price), median worst stock drawdown in the span -55% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TDG | 2008-01-03 → 2025-11-28 | 17.9 | 6 | 54% | +8125% | +640% | 45% | -63% | -11% | +270% | +22% |
| 2382.HK | 2012-03-02 → 2022-02-28 | 10.0 | 3 | 78% | +7825% | +2298% | 73% | -64% | -17% | +773% | +90% |
| AVGO | 2014-10-20 → 2026-12-31 | 12.2 | 2 | 46% | +6530% | +619% | 47% | -48% | +129% | +214% | +822% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 3 | 79% | +5612% | +1134% | 62% | -82% | -10% | +638% | +162% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 3 | 75% | +5097% | +1310% | 67% | -85% | +45% | +234% | +115% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 5 | 43% | +5064% | +364% | 39% | -38% | +27% | +41% | +81% |
| REGN | 2009-07-29 → 2024-10-09 | 15.2 | 9 | 47% | +4630% | +318% | 37% | -54% | -18% | +610% | +30% |
| MELI | 2010-04-19 → 2025-11-28 | 15.6 | 11 | 71% | +4241% | +397% | 43% | -69% | -13% | +233% | +19% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 64% | +4069% | +1113% | 67% | -52% | -27% | +574% | +100% |
| AXON | 2013-08-20 → 2026-05-29 | 12.8 | 9 | 63% | +4028% | +92% | 18% | -60% | -44% | +42% | +34% |
| BKNG | 2008-05-30 → 2025-12-31 | 17.6 | 5 | 43% | +3946% | +959% | 64% | -66% | -22% | +919% | +17% |
| NVDA | 2017-05-16 → 2026-12-31 | 9.6 | 3 | 67% | +3894% | +203% | 30% | -66% | -14% | +210% | +266% |
| DPLM.L | 2009-10-27 → 2026-12-31 | 17.2 | 12 | 46% | +3399% | +88% | 18% | -48% | -19% | +129% | +18% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 5 | 66% | +3268% | +876% | 65% | -64% | -17% | +365% | +22% |
| SMCI | 2012-01-19 → 2025-10-29 | 13.8 | 4 | 37% | +3046% | +366% | 45% | -85% | -5% | +158% | +42% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 2 | 22% | +2893% | +193% | 32% | -54% | +22% | +140% | +921% |
| NVMI.TA | 2016-05-11 → 2026-10-30 | 10.5 | 3 | 66% | +2671% | +147% | 27% | -52% | -10% | +139% | +236% |
| CPRT | 2009-08-18 → 2025-03-05 | 15.5 | 3 | 37% | +2380% | +317% | 44% | -44% | -5% | +334% | +169% |
| BEAN.SW | 2010-06-03 → 2026-11-30 | 16.5 | 3 | 26% | +2237% | +108% | 23% | -48% | -14% | +66% | +267% |
| RMS.PA | 2009-09-14 → 2025-07-23 | 15.9 | 15 | 65% | +2134% | +176% | 33% | -46% | -13% | +54% | +15% |
| HEI | 2012-12-12 → 2026-05-29 | 13.5 | 5 | 24% | +2035% | +43% | 12% | -58% | -1% | +23% | +61% |
| ODFL | 2012-10-19 → 2023-12-12 | 11.1 | 2 | 36% | +1840% | +157% | 32% | -38% | +23% | +110% | +654% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 9 | 59% | +1819% | +230% | 40% | -77% | -15% | +153% | +16% |
| URI | 2012-12-24 → 2025-11-28 | 12.9 | 2 | 43% | +1771% | +187% | 36% | -64% | +34% | +115% | +553% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 10 | 67% | +1668% | +508% | 63% | -70% | -9% | +189% | +16% |
| ULTA | 2010-09-10 → 2023-07-31 | 12.9 | 6 | 59% | +1616% | +348% | 53% | -65% | -6% | +231% | +34% |
| SIKA.SW | 2009-07-31 → 2023-06-26 | 13.9 | 4 | 27% | +1609% | +108% | 26% | -52% | -3% | +82% | +100% |
| PANW | 2014-02-07 → 2025-11-26 | 11.8 | 7 | 76% | +1591% | +387% | 56% | -48% | -23% | +204% | +26% |
| FTNT | 2010-11-23 → 2023-11-30 | 13.0 | 10 | 67% | +1572% | +366% | 55% | -51% | -14% | +77% | +10% |
| RHM.DE | 2010-12-23 → 2026-12-31 | 16.0 | 2 | 12% | +1526% | -62% | -35% | -67% | -59% | -8% | +4156% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 60; median capture 39%, median share of time held 52%, median round trips 4, median re-buy price vs the previous exit +36.0% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TDG | 2008-01-03 → 2025-11-28 | 17.9 | 6 | 35% | +8125% | +154% | 21% | -63% | -10% | +270% | +28% |
| 2382.HK | 2012-03-02 → 2022-02-28 | 10.0 | 3 | 78% | +7825% | +2298% | 73% | -64% | -17% | +773% | +90% |
| AVGO | 2014-10-20 → 2026-12-31 | 12.2 | 2 | 42% | +6530% | +380% | 37% | -48% | +53% | +214% | +1282% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 3 | 79% | +5612% | +1134% | 62% | -82% | -10% | +638% | +162% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 4 | 70% | +5097% | +973% | 60% | -85% | +19% | +191% | +31% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 5 | 34% | +5064% | +191% | 27% | -38% | -11% | +41% | +96% |
| MELI | 2010-04-19 → 2025-11-28 | 15.6 | 11 | 71% | +4241% | +397% | 43% | -69% | -13% | +233% | +19% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 63% | +4069% | +937% | 63% | -52% | -27% | +406% | +25% |
| BKNG | 2008-05-30 → 2025-04-30 | 16.9 | 5 | 41% | +3732% | +903% | 63% | -66% | -22% | +919% | +17% |
| DPLM.L | 2009-10-27 → 2026-12-31 | 17.2 | 12 | 46% | +3399% | +88% | 18% | -48% | -19% | +129% | +18% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 5 | 66% | +3268% | +876% | 65% | -64% | -17% | +365% | +22% |
| SMCI | 2012-01-19 → 2025-10-29 | 13.8 | 4 | 37% | +3046% | +366% | 45% | -85% | -5% | +158% | +42% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 2 | 22% | +2893% | +193% | 32% | -54% | +22% | +140% | +921% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 9 | 42% | +2740% | +39% | 10% | -54% | -18% | +155% | +30% |
| NVDA | 2017-12-27 → 2026-12-31 | 9.0 | 3 | 59% | +2664% | +43% | 11% | -66% | -35% | +179% | +349% |
| AXON | 2014-01-14 → 2026-05-29 | 12.4 | 10 | 57% | +2383% | -41% | -16% | -60% | -44% | +42% | +34% |
| HEI | 2012-12-12 → 2026-05-29 | 13.5 | 5 | 24% | +2035% | +43% | 12% | -58% | -1% | +23% | +61% |
| BEAN.SW | 2010-08-09 → 2026-11-30 | 16.3 | 3 | 18% | +1833% | +84% | 21% | -48% | -14% | +47% | +250% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 9 | 50% | +1819% | +148% | 31% | -77% | -20% | +153% | +16% |
| RMS.PA | 2010-08-13 → 2025-07-23 | 14.9 | 15 | 60% | +1769% | +186% | 36% | -46% | -13% | +54% | +13% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 12 | 61% | +1668% | +430% | 58% | -70% | -9% | +142% | +15% |
| PANW | 2014-02-07 → 2025-05-30 | 11.3 | 9 | 58% | +1656% | +281% | 47% | -48% | -23% | +105% | +24% |
| SIKA.SW | 2009-07-31 → 2023-06-26 | 13.9 | 3 | 21% | +1609% | +130% | 29% | -52% | +2% | +95% | +375% |
| FTNT | 2010-11-23 → 2023-11-30 | 13.0 | 11 | 61% | +1572% | +243% | 44% | -51% | -14% | +77% | +15% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 5 | 22% | +1555% | +41% | 12% | -64% | -9% | +42% | +48% |
| FTAI | 2019-11-05 → 2026-11-30 | 7.1 | 2 | 32% | +1523% | -28% | -12% | -73% | -34% | +9% | +2151% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 5 | 49% | +1471% | +133% | 31% | -61% | -34% | +149% | +64% |
| TSLA | 2014-02-13 → 2023-02-28 | 9.0 | 3 | 45% | +1446% | -20% | -8% | -74% | -12% | -4% | +521% |
| NOW | 2014-08-28 → 2025-10-31 | 11.2 | 5 | 75% | +1444% | +568% | 69% | -51% | -27% | +574% | +26% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 71% | +1437% | +517% | 67% | -64% | -10% | +290% | +55% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 57; median capture 24%, median share of time held 42%, median round trips 6, median re-buy price vs the previous exit +26.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 57% | +9097% | +1129% | 55% | -64% | -11% | +382% | +35% |
| TDG | 2008-01-03 → 2024-11-27 | 16.9 | 6 | 29% | +6968% | +155% | 22% | -63% | -10% | +227% | +24% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 3 | 31% | +6125% | +162% | 23% | -48% | -12% | +234% | +853% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 6 | 52% | +5612% | +125% | 20% | -82% | -28% | +130% | +48% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 6 | 56% | +5097% | +2820% | 85% | -85% | -23% | +680% | +18% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 7 | 25% | +5064% | +125% | 21% | -38% | -11% | +38% | +26% |
| MELI | 2010-04-19 → 2025-08-14 | 15.3 | 16 | 43% | +4761% | +31% | 7% | -69% | -27% | +74% | +23% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 12 | 42% | +3999% | +63% | 13% | -59% | -27% | +45% | +18% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 47% | +3634% | +31% | 7% | -66% | -27% | +125% | +134% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 11 | 42% | +3268% | +129% | 24% | -64% | -17% | +139% | +19% |
| DPLM.L | 2009-10-27 → 2026-11-19 | 17.1 | 16 | 41% | +3253% | -14% | -4% | -48% | -19% | +17% | +17% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 11 | 36% | +2740% | +38% | 10% | -54% | -18% | +97% | +15% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 34% | +2436% | +360% | 47% | -66% | -22% | +386% | +22% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 22% | +2059% | -36% | -14% | -73% | -34% | +34% | +1100% |
| HEI | 2012-12-12 → 2025-10-31 | 12.9 | 3 | 12% | +1848% | +33% | 10% | -58% | +2% | +23% | +548% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 46% | +1819% | +88% | 21% | -77% | -20% | +71% | +22% |
| FTNT | 2010-11-23 → 2023-08-31 | 12.8 | 13 | 57% | +1815% | +150% | 31% | -51% | -19% | +103% | +20% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| TSLA | 2014-02-13 → 2022-10-31 | 8.7 | 3 | 33% | +1610% | +4% | 1% | -61% | -5% | +13% | +507% |
| SIKA.SW | 2009-07-31 → 2023-06-26 | 13.9 | 2 | 16% | +1609% | +99% | 24% | -52% | +2% | +95% | +761% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 5 | 20% | +1555% | +69% | 19% | -64% | -9% | +71% | +48% |
| NOW | 2014-08-28 → 2025-07-16 | 10.9 | 11 | 56% | +1524% | +206% | 40% | -51% | -14% | +119% | +19% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 4 | 30% | +1471% | +203% | 40% | -61% | -11% | +149% | +83% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 57% | +1456% | +238% | 44% | -48% | -23% | +105% | +24% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 64% | +1437% | +711% | 77% | -64% | -10% | +412% | +23% |
| RMS.PA | 2010-11-08 → 2025-07-23 | 14.7 | 16 | 52% | +1406% | +74% | 20% | -46% | -23% | +46% | +15% |
| XYZ | 2016-12-13 → 2021-11-30 | 5.0 | 3 | 69% | +1381% | +94% | 25% | -62% | -45% | +340% | +255% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 84% | +1331% | +340% | 56% | -48% | -14% | +328% | +50% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 50% | +1303% | +359% | 58% | -58% | -16% | +112% | +27% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 58; median capture 27%, median share of time held 42%, median round trips 6, median re-buy price vs the previous exit +26.9% (100% of re-entries above the exit price), median worst stock drawdown in the span -55% vs median worst trade -12%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 56% | +9097% | +1146% | 56% | -64% | -11% | +389% | +35% |
| TDG | 2008-01-03 → 2024-11-27 | 16.9 | 6 | 29% | +6968% | +155% | 22% | -63% | -10% | +227% | +24% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 3 | 31% | +6125% | +162% | 23% | -48% | -12% | +234% | +853% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 6 | 51% | +5612% | +365% | 38% | -82% | -28% | +173% | +48% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 6 | 56% | +5097% | +2820% | 85% | -85% | -23% | +680% | +18% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 7 | 25% | +5064% | +125% | 21% | -38% | -11% | +38% | +26% |
| MELI | 2010-04-19 → 2025-08-14 | 15.3 | 16 | 43% | +4761% | +31% | 7% | -69% | -27% | +74% | +23% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 12 | 41% | +3999% | +14% | 4% | -59% | -27% | +45% | +18% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 45% | +3634% | +69% | 15% | -66% | -16% | +125% | +99% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 11 | 42% | +3268% | +129% | 24% | -64% | -17% | +139% | +19% |
| DPLM.L | 2009-10-27 → 2026-11-19 | 17.1 | 16 | 41% | +3253% | -14% | -4% | -48% | -19% | +17% | +17% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 24% | +3042% | +687% | 60% | -72% | +31% | +158% | +121% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 11 | 36% | +2740% | +38% | 10% | -54% | -18% | +97% | +15% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 34% | +2436% | +360% | 47% | -66% | -22% | +386% | +22% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| HEI | 2012-12-12 → 2025-10-31 | 12.9 | 3 | 12% | +1848% | +33% | 10% | -58% | +2% | +23% | +548% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 46% | +1819% | +88% | 21% | -77% | -20% | +71% | +22% |
| FTNT | 2010-11-23 → 2023-08-31 | 12.8 | 13 | 57% | +1815% | +150% | 31% | -51% | -19% | +103% | +20% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 29% | +1738% | +12% | 4% | -61% | -5% | +13% | +507% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| SIKA.SW | 2009-07-31 → 2023-06-26 | 13.9 | 2 | 16% | +1609% | +99% | 24% | -52% | +2% | +95% | +761% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 5 | 20% | +1555% | +69% | 19% | -64% | -9% | +71% | +48% |
| NOW | 2014-08-28 → 2025-07-16 | 10.9 | 11 | 56% | +1524% | +206% | 40% | -51% | -14% | +119% | +19% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 4 | 30% | +1471% | +203% | 40% | -61% | -11% | +149% | +83% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 57% | +1456% | +238% | 44% | -48% | -23% | +105% | +24% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 59% | +1437% | +715% | 77% | -64% | -10% | +415% | +22% |
| RMS.PA | 2010-11-08 → 2025-07-23 | 14.7 | 16 | 52% | +1406% | +74% | 20% | -46% | -23% | +46% | +15% |
| XYZ | 2016-12-13 → 2021-11-30 | 5.0 | 4 | 63% | +1381% | +52% | 16% | -62% | -45% | +317% | +32% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 84% | +1331% | +351% | 57% | -48% | -14% | +339% | +50% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 60; median capture 31%, median share of time held 42%, median round trips 5, median re-buy price vs the previous exit +30.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 56% | +9097% | +1146% | 56% | -64% | -11% | +389% | +35% |
| TDG | 2008-01-03 → 2024-11-27 | 16.9 | 6 | 35% | +6968% | +283% | 32% | -63% | -10% | +227% | +24% |
| AXON | 2013-08-20 → 2025-09-08 | 12.1 | 13 | 42% | +6713% | +93% | 16% | -59% | -18% | +45% | +17% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 3 | 31% | +6125% | +162% | 23% | -48% | -12% | +234% | +853% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 6 | 50% | +5612% | +445% | 42% | -82% | -28% | +173% | +48% |
| NVDA | 2017-05-16 → 2026-11-05 | 9.5 | 5 | 50% | +5296% | +248% | 31% | -66% | -15% | +151% | +86% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 6 | 59% | +5097% | +3099% | 88% | -85% | -23% | +884% | +18% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 6 | 21% | +5064% | +160% | 24% | -38% | -11% | +41% | +11% |
| MELI | 2010-04-19 → 2025-08-14 | 15.3 | 16 | 42% | +4761% | +37% | 8% | -69% | -27% | +75% | +23% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 7 | 50% | +4069% | +360% | 41% | -52% | -27% | +172% | +42% |
| RHM.DE | 2010-12-23 → 2026-02-27 | 15.2 | 2 | 7% | +3345% | -19% | -6% | -65% | -12% | -8% | +4156% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 10 | 37% | +3268% | +98% | 19% | -64% | -17% | +139% | +19% |
| DPLM.L | 2009-10-27 → 2026-11-19 | 17.1 | 16 | 40% | +3253% | -10% | -3% | -48% | -19% | +17% | +16% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 22% | +3042% | +665% | 59% | -72% | +27% | +158% | +125% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 44% | +2740% | +271% | 39% | -54% | -18% | +449% | +14% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 33% | +2436% | +385% | 49% | -66% | -22% | +412% | +22% |
| RMS.PA | 2009-09-14 → 2025-07-23 | 15.9 | 17 | 42% | +2134% | +76% | 18% | -46% | -13% | +43% | +13% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| HEI | 2012-12-12 → 2025-10-31 | 12.9 | 3 | 12% | +1848% | +33% | 10% | -58% | +2% | +23% | +548% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 49% | +1826% | +76% | 19% | -51% | -19% | +83% | +20% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 11 | 49% | +1819% | +74% | 19% | -77% | -20% | +71% | +23% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 29% | +1738% | +12% | 4% | -61% | -5% | +13% | +507% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 13 | 55% | +1668% | +221% | 41% | -70% | -18% | +144% | +19% |
| SIKA.SW | 2009-07-31 → 2023-06-26 | 13.9 | 2 | 16% | +1609% | +99% | 24% | -52% | +2% | +95% | +761% |
| XYZ | 2016-12-13 → 2021-10-05 | 4.8 | 4 | 55% | +1577% | +62% | 17% | -62% | -45% | +317% | +32% |
| NOW | 2014-08-28 → 2025-07-16 | 10.9 | 11 | 55% | +1524% | +193% | 39% | -51% | -14% | +104% | +19% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 34% | +1506% | +84% | 22% | -33% | -7% | +76% | +9% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 4 | 30% | +1471% | +203% | 40% | -61% | -11% | +149% | +83% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 54% | +1456% | +124% | 29% | -48% | -23% | +54% | +28% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 59% | +1437% | +715% | 77% | -64% | -10% | +415% | +22% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 20, 2009: 34, 2010: 37, 2011: 32, 2012: 50, 2013: 41, 2014: 38, 2015: 55, 2016: 50, 2017: 57, 2018: 61, 2019: 59, 2020: 52, 2021: 74, 2022: 78, 2023: 41, 2024: 56, 2025: 66, 2026: 64. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| TDG | 2008-11-28 | 2025-10-31 | 113 | 2008, 2009, 2010, 2012, 2013, 2014, 2015, 2016, 2017, 2019, 2020, 2024, 2025 |
| AMZN | 2008-11-28 | 2021-05-31 | 103 | 2008, 2009, 2010, 2011, 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| NFLX | 2009-10-30 | 2020-01-31 | 99 | 2009, 2010, 2011, 2012, 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| MELI | 2010-12-31 | 2025-10-31 | 90 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| LOTB.BR | 2008-11-28 | 2025-02-28 | 89 | 2008, 2009, 2010, 2013, 2015, 2016, 2017, 2021, 2022, 2023, 2024, 2025 |
| MPWR | 2009-02-27 | 2025-01-31 | 87 | 2009, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| AXON | 2013-07-31 | 2026-04-30 | 85 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| BKNG | 2008-11-28 | 2025-11-28 | 83 | 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2024, 2025 |
| ANET | 2017-07-31 | 2026-12-31 | 80 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| NVDA | 2017-04-28 | 2026-11-30 | 80 | 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026 |
| SHOP.TO | 2017-12-29 | 2026-10-30 | 76 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| 2382.HK | 2014-04-30 | 2022-01-31 | 74 | 2014, 2015, 2016, 2017, 2018, 2019, 2021, 2022 |
| URI | 2013-01-31 | 2025-10-31 | 72 | 2013, 2014, 2015, 2018, 2022, 2023, 2024, 2025 |
| CPRT | 2008-11-28 | 2024-11-29 | 71 | 2008, 2009, 2017, 2018, 2019, 2020, 2021, 2023, 2024 |
| DXCM | 2014-02-28 | 2022-03-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| AVGO | 2014-11-28 | 2026-12-31 | 67 | 2014, 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| ULTA | 2010-08-31 | 2023-06-30 | 66 | 2010, 2011, 2012, 2013, 2016, 2017, 2022, 2023 |
| ADBE | 2016-08-31 | 2021-12-31 | 65 | 2016, 2017, 2018, 2019, 2020, 2021 |
| REGN | 2011-10-31 | 2024-03-29 | 65 | 2011, 2012, 2013, 2014, 2015, 2016, 2023, 2024 |
| FTNT | 2012-06-29 | 2023-10-31 | 64 | 2012, 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2023 |
| AAPL | 2008-11-28 | 2016-06-30 | 63 | 2008, 2009, 2010, 2011, 2012, 2013, 2015, 2016 |
| GMAB.CO | 2014-01-31 | 2022-02-28 | 63 | 2014, 2015, 2016, 2017, 2018, 2021, 2022 |
| RMS.PA | 2008-11-28 | 2024-11-29 | 62 | 2008, 2009, 2010, 2012, 2013, 2021, 2022, 2023, 2024 |
| PANW | 2015-06-30 | 2025-08-29 | 62 | 2015, 2016, 2019, 2020, 2022, 2023, 2024, 2025 |
| 0700.HK | 2014-01-31 | 2019-01-31 | 61 | 2014, 2015, 2016, 2017, 2018, 2019 |
| NOW | 2015-04-30 | 2025-09-30 | 61 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| VEEV | 2017-02-28 | 2022-01-31 | 60 | 2017, 2018, 2019, 2020, 2021, 2022 |
| EVO.ST | 2017-10-31 | 2022-08-31 | 59 | 2017, 2018, 2019, 2020, 2021, 2022 |
| ERF.PA | 2012-05-31 | 2022-05-31 | 57 | 2012, 2013, 2014, 2017, 2018, 2021, 2022 |
| META | 2015-01-30 | 2026-03-31 | 57 | 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| NVMI.TA | 2017-12-29 | 2026-09-30 | 56 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| BEAN.SW | 2010-04-30 | 2026-10-30 | 54 | 2010, 2011, 2012, 2020, 2021, 2025, 2026 |
| ISRG | 2008-11-28 | 2025-08-29 | 54 | 2008, 2009, 2012, 2013, 2017, 2018, 2019, 2020, 2024, 2025 |
| GILD | 2008-11-28 | 2016-02-29 | 53 | 2008, 2009, 2010, 2013, 2014, 2015, 2016 |
| TSLA | 2013-11-29 | 2023-01-31 | 53 | 2013, 2014, 2015, 2016, 2020, 2021, 2022, 2023 |
| CRM | 2008-11-28 | 2020-06-30 | 52 | 2008, 2009, 2010, 2011, 2012, 2019, 2020 |
| NEM.DE | 2015-10-30 | 2020-10-30 | 49 | 2015, 2016, 2017, 2018, 2019, 2020 |
| KLAC | 2012-08-31 | 2023-09-29 | 49 | 2012, 2017, 2018, 2020, 2021, 2022, 2023 |
| ODFL | 2012-05-31 | 2023-10-31 | 48 | 2012, 2013, 2014, 2015, 2022, 2023 |
| ILMN | 2008-11-28 | 2019-10-31 | 48 | 2008, 2009, 2010, 2014, 2015, 2016, 2019 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 14, 2009: 22, 2010: 24, 2011: 19, 2012: 27, 2013: 26, 2014: 30, 2015: 49, 2016: 42, 2017: 39, 2018: 41, 2019: 42, 2020: 41, 2021: 53, 2022: 48, 2023: 19, 2024: 31, 2025: 46, 2026: 45. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AMZN | 2008-11-28 | 2021-05-31 | 103 | 2008, 2009, 2010, 2011, 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| NFLX | 2009-10-30 | 2020-01-31 | 99 | 2009, 2010, 2011, 2012, 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| MELI | 2010-12-31 | 2025-10-31 | 90 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| 2382.HK | 2014-04-30 | 2022-01-31 | 74 | 2014, 2015, 2016, 2017, 2018, 2019, 2021, 2022 |
| BKNG | 2008-11-28 | 2025-03-31 | 73 | 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2024, 2025 |
| DXCM | 2014-02-28 | 2022-03-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| TDG | 2012-01-31 | 2025-10-31 | 70 | 2012, 2013, 2014, 2015, 2016, 2017, 2025 |
| AXON | 2014-11-28 | 2026-04-30 | 69 | 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| SHOP.TO | 2018-10-31 | 2026-10-30 | 66 | 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| NVDA | 2017-07-31 | 2026-11-30 | 65 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| LOTB.BR | 2015-12-31 | 2025-02-28 | 64 | 2015, 2016, 2017, 2021, 2022, 2023, 2024, 2025 |
| ANET | 2017-07-31 | 2026-12-31 | 64 | 2017, 2018, 2019, 2024, 2025, 2026 |
| AAPL | 2008-11-28 | 2016-06-30 | 63 | 2008, 2009, 2010, 2011, 2012, 2013, 2015, 2016 |
| NOW | 2015-07-31 | 2025-09-30 | 58 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| ULTA | 2010-08-31 | 2017-09-29 | 58 | 2010, 2011, 2012, 2013, 2016, 2017 |
| ERF.PA | 2012-05-31 | 2022-05-31 | 57 | 2012, 2013, 2014, 2017, 2018, 2021, 2022 |
| VEEV | 2017-05-31 | 2022-01-31 | 57 | 2017, 2018, 2019, 2020, 2021, 2022 |
| AVGO | 2015-04-30 | 2026-12-31 | 56 | 2015, 2016, 2017, 2018, 2025, 2026 |
| MPWR | 2015-06-30 | 2022-11-30 | 53 | 2015, 2016, 2017, 2018, 2021, 2022 |
| TSLA | 2013-11-29 | 2023-01-31 | 53 | 2013, 2014, 2015, 2016, 2020, 2021, 2022, 2023 |
| EVO.ST | 2018-07-31 | 2022-08-31 | 50 | 2018, 2019, 2020, 2021, 2022 |
| FTNT | 2015-11-30 | 2023-10-31 | 50 | 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| INCY | 2011-10-31 | 2026-12-31 | 47 | 2011, 2012, 2014, 2015, 2016, 2017, 2026 |
| 0700.HK | 2015-04-30 | 2019-01-31 | 46 | 2015, 2016, 2017, 2018, 2019 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| DPLM.L | 2011-06-30 | 2026-12-31 | 45 | 2011, 2012, 2013, 2014, 2026 |
| ADBE | 2018-01-31 | 2021-08-31 | 44 | 2018, 2019, 2020, 2021 |
| NTRA | 2021-01-29 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| CRM | 2008-11-28 | 2020-06-30 | 41 | 2008, 2009, 2010, 2011, 2012, 2019, 2020 |
| FTAI | 2018-06-29 | 2026-10-30 | 41 | 2018, 2024, 2025, 2026 |
| SMCI | 2011-09-30 | 2025-08-29 | 41 | 2011, 2012, 2015, 2016, 2024, 2025 |
| UTHR | 2008-11-28 | 2015-10-30 | 40 | 2008, 2009, 2010, 2014, 2015 |
| REGN | 2012-12-31 | 2016-03-31 | 40 | 2012, 2013, 2014, 2015, 2016 |
| TEAM | 2018-12-31 | 2022-02-28 | 39 | 2018, 2019, 2020, 2021, 2022 |
| XYZ | 2018-10-31 | 2022-05-31 | 39 | 2018, 2019, 2020, 2021, 2022 |
| ILMN | 2008-11-28 | 2016-02-29 | 38 | 2008, 2009, 2010, 2014, 2015, 2016 |
| PANW | 2015-11-30 | 2025-04-30 | 37 | 2015, 2016, 2019, 2020, 2022, 2023, 2024, 2025 |
| CNC | 2012-08-31 | 2016-12-30 | 37 | 2012, 2013, 2015, 2016 |
| TWLO | 2019-04-30 | 2022-04-29 | 37 | 2019, 2020, 2021, 2022 |
| PWR | 2008-12-31 | 2026-12-31 | 37 | 2008, 2009, 2024, 2025, 2026 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 9, 2009: 19, 2010: 17, 2011: 13, 2012: 18, 2013: 24, 2014: 20, 2015: 22, 2016: 20, 2017: 22, 2018: 19, 2019: 15, 2020: 17, 2021: 15, 2022: 21, 2023: 18, 2024: 20, 2025: 21, 2026: 17. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NFLX | 2009-10-30 | 2019-04-30 | 58 | 2009, 2010, 2011, 2014, 2015, 2016, 2017, 2018, 2019 |
| BKNG | 2008-11-28 | 2014-01-31 | 51 | 2008, 2009, 2010, 2011, 2012, 2013, 2014 |
| ULTA | 2010-08-31 | 2017-05-31 | 45 | 2010, 2011, 2012, 2013, 2016, 2017 |
| 2382.HK | 2014-04-30 | 2018-11-30 | 45 | 2014, 2015, 2016, 2017, 2018 |
| DXCM | 2014-02-28 | 2020-09-30 | 42 | 2014, 2015, 2016, 2019, 2020 |
| NVDA | 2017-07-31 | 2025-09-30 | 41 | 2017, 2018, 2021, 2022, 2024, 2025 |
| TSLA | 2013-11-29 | 2022-09-30 | 39 | 2013, 2014, 2015, 2020, 2021, 2022 |
| SHOP.TO | 2018-10-31 | 2021-11-30 | 38 | 2018, 2019, 2020, 2021 |
| AMZN | 2008-11-28 | 2018-08-31 | 38 | 2008, 2009, 2010, 2011, 2016, 2017, 2018 |
| FIX | 2023-03-31 | 2026-11-30 | 36 | 2023, 2024, 2025, 2026 |
| AAPL | 2008-11-28 | 2012-11-30 | 34 | 2008, 2009, 2010, 2011, 2012 |
| MELI | 2010-12-31 | 2021-02-26 | 30 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021 |
| HTHT | 2016-11-30 | 2019-03-29 | 29 | 2016, 2017, 2018, 2019 |
| VEEV | 2017-05-31 | 2020-07-31 | 29 | 2017, 2018, 2019, 2020 |
| AXON | 2014-12-31 | 2025-06-30 | 27 | 2014, 2015, 2019, 2020, 2024, 2025 |
| ANET | 2017-08-31 | 2024-12-31 | 27 | 2017, 2018, 2024 |
| EVO.ST | 2018-07-31 | 2022-02-28 | 27 | 2018, 2020, 2021, 2022 |
| ILMN | 2008-11-28 | 2015-08-31 | 26 | 2008, 2009, 2014, 2015 |
| PLTR | 2024-10-31 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| FTNT | 2019-11-29 | 2023-07-31 | 24 | 2019, 2020, 2021, 2022, 2023 |
| LOTB.BR | 2016-01-29 | 2024-03-29 | 24 | 2016, 2017, 2022, 2023, 2024 |
| ERF.PA | 2012-05-31 | 2014-03-31 | 23 | 2012, 2013, 2014 |
| FTAI | 2024-01-31 | 2026-02-27 | 23 | 2024, 2025, 2026 |
| CMG | 2010-11-30 | 2012-07-31 | 21 | 2010, 2011, 2012 |
| AVGO | 2015-04-30 | 2017-10-31 | 21 | 2015, 2016, 2017 |
| RMS.PA | 2012-02-29 | 2024-05-31 | 21 | 2012, 2013, 2023, 2024 |
| SMCI | 2015-02-27 | 2025-03-31 | 20 | 2015, 2016, 2024, 2025 |
| TWLO | 2019-04-30 | 2020-11-30 | 20 | 2019, 2020 |
| TDG | 2012-04-30 | 2014-02-28 | 19 | 2012, 2013, 2014 |
| REGN | 2012-12-31 | 2015-01-30 | 19 | 2012, 2013, 2014, 2015 |
| TEAM | 2018-12-31 | 2020-05-29 | 18 | 2018, 2019, 2020 |
| CRDO | 2025-05-30 | 2026-10-30 | 18 | 2025, 2026 |
| UTHR | 2008-12-31 | 2014-12-31 | 17 | 2008, 2009, 2010, 2014 |
| XYZ | 2018-10-31 | 2021-10-29 | 17 | 2018, 2019, 2021 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| ASM.AS | 2020-03-31 | 2023-01-31 | 16 | 2020, 2021, 2022, 2023 |
| INCY | 2014-08-29 | 2015-11-30 | 16 | 2014, 2015 |
| NEM.DE | 2016-02-29 | 2017-10-31 | 16 | 2016, 2017 |
| PANW | 2015-11-30 | 2023-01-31 | 16 | 2015, 2016, 2022, 2023 |
| TFII.TO | 2012-10-31 | 2023-03-31 | 16 | 2012, 2013, 2022, 2023 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 9, 2009: 19, 2010: 17, 2011: 13, 2012: 18, 2013: 24, 2014: 20, 2015: 22, 2016: 20, 2017: 22, 2018: 19, 2019: 15, 2020: 17, 2021: 15, 2022: 21, 2023: 18, 2024: 20, 2025: 21, 2026: 17. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NFLX | 2009-10-30 | 2019-04-30 | 58 | 2009, 2010, 2011, 2014, 2015, 2016, 2017, 2018, 2019 |
| BKNG | 2008-11-28 | 2014-01-31 | 51 | 2008, 2009, 2010, 2011, 2012, 2013, 2014 |
| ULTA | 2010-08-31 | 2017-05-31 | 45 | 2010, 2011, 2012, 2013, 2016, 2017 |
| 2382.HK | 2014-04-30 | 2018-11-30 | 45 | 2014, 2015, 2016, 2017, 2018 |
| DXCM | 2014-02-28 | 2020-09-30 | 42 | 2014, 2015, 2016, 2019, 2020 |
| NVDA | 2017-07-31 | 2025-09-30 | 41 | 2017, 2018, 2021, 2022, 2024, 2025 |
| TSLA | 2013-11-29 | 2022-09-30 | 39 | 2013, 2014, 2015, 2020, 2021, 2022 |
| SHOP.TO | 2018-10-31 | 2021-11-30 | 38 | 2018, 2019, 2020, 2021 |
| AMZN | 2008-11-28 | 2018-08-31 | 38 | 2008, 2009, 2010, 2011, 2016, 2017, 2018 |
| FIX | 2023-03-31 | 2026-11-30 | 36 | 2023, 2024, 2025, 2026 |
| AAPL | 2008-11-28 | 2012-11-30 | 34 | 2008, 2009, 2010, 2011, 2012 |
| MELI | 2010-12-31 | 2021-02-26 | 30 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021 |
| HTHT | 2016-11-30 | 2019-03-29 | 29 | 2016, 2017, 2018, 2019 |
| VEEV | 2017-05-31 | 2020-07-31 | 29 | 2017, 2018, 2019, 2020 |
| AXON | 2014-12-31 | 2025-06-30 | 27 | 2014, 2015, 2019, 2020, 2024, 2025 |
| ANET | 2017-08-31 | 2024-12-31 | 27 | 2017, 2018, 2024 |
| EVO.ST | 2018-07-31 | 2022-02-28 | 27 | 2018, 2020, 2021, 2022 |
| ILMN | 2008-11-28 | 2015-08-31 | 26 | 2008, 2009, 2014, 2015 |
| PLTR | 2024-10-31 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| FTNT | 2019-11-29 | 2023-07-31 | 24 | 2019, 2020, 2021, 2022, 2023 |
| LOTB.BR | 2016-01-29 | 2024-03-29 | 24 | 2016, 2017, 2022, 2023, 2024 |
| ERF.PA | 2012-05-31 | 2014-03-31 | 23 | 2012, 2013, 2014 |
| FTAI | 2024-01-31 | 2026-02-27 | 23 | 2024, 2025, 2026 |
| CMG | 2010-11-30 | 2012-07-31 | 21 | 2010, 2011, 2012 |
| AVGO | 2015-04-30 | 2017-10-31 | 21 | 2015, 2016, 2017 |
| RMS.PA | 2012-02-29 | 2024-05-31 | 21 | 2012, 2013, 2023, 2024 |
| SMCI | 2015-02-27 | 2025-03-31 | 20 | 2015, 2016, 2024, 2025 |
| TWLO | 2019-04-30 | 2020-11-30 | 20 | 2019, 2020 |
| TDG | 2012-04-30 | 2014-02-28 | 19 | 2012, 2013, 2014 |
| REGN | 2012-12-31 | 2015-01-30 | 19 | 2012, 2013, 2014, 2015 |
| TEAM | 2018-12-31 | 2020-05-29 | 18 | 2018, 2019, 2020 |
| CRDO | 2025-05-30 | 2026-10-30 | 18 | 2025, 2026 |
| UTHR | 2008-12-31 | 2014-12-31 | 17 | 2008, 2009, 2010, 2014 |
| XYZ | 2018-10-31 | 2021-10-29 | 17 | 2018, 2019, 2021 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| ASM.AS | 2020-03-31 | 2023-01-31 | 16 | 2020, 2021, 2022, 2023 |
| INCY | 2014-08-29 | 2015-11-30 | 16 | 2014, 2015 |
| NEM.DE | 2016-02-29 | 2017-10-31 | 16 | 2016, 2017 |
| PANW | 2015-11-30 | 2023-01-31 | 16 | 2015, 2016, 2022, 2023 |
| TFII.TO | 2012-10-31 | 2023-03-31 | 16 | 2012, 2013, 2022, 2023 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 11, 2009: 22, 2010: 19, 2011: 19, 2012: 17, 2013: 21, 2014: 19, 2015: 19, 2016: 21, 2017: 26, 2018: 19, 2019: 17, 2020: 17, 2021: 19, 2022: 30, 2023: 26, 2024: 21, 2025: 16, 2026: 17. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NFLX | 2009-10-30 | 2019-04-30 | 53 | 2009, 2010, 2011, 2014, 2015, 2016, 2017, 2018, 2019 |
| NVDA | 2017-04-28 | 2025-03-31 | 49 | 2017, 2018, 2021, 2022, 2023, 2024, 2025 |
| SHOP.TO | 2017-12-29 | 2021-11-30 | 47 | 2017, 2018, 2019, 2020, 2021 |
| BKNG | 2008-11-28 | 2013-11-29 | 46 | 2008, 2009, 2010, 2011, 2012, 2013 |
| ULTA | 2010-09-30 | 2023-04-28 | 43 | 2010, 2011, 2012, 2013, 2016, 2017, 2022, 2023 |
| DXCM | 2014-02-28 | 2020-09-30 | 40 | 2014, 2015, 2016, 2019, 2020 |
| TSLA | 2013-11-29 | 2022-09-30 | 39 | 2013, 2014, 2015, 2020, 2021, 2022 |
| ANET | 2017-08-31 | 2024-07-31 | 39 | 2017, 2018, 2022, 2023, 2024 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 38 | 2014, 2015, 2016, 2017, 2018 |
| GMAB.CO | 2014-01-31 | 2017-09-29 | 38 | 2014, 2015, 2016, 2017 |
| FIX | 2023-03-31 | 2026-11-30 | 32 | 2023, 2024, 2025, 2026 |
| AMZN | 2008-12-31 | 2017-05-31 | 30 | 2008, 2009, 2010, 2011, 2016, 2017 |
| REGN | 2011-10-31 | 2023-09-29 | 29 | 2011, 2012, 2013, 2014, 2023 |
| GILD | 2008-11-28 | 2014-10-31 | 28 | 2008, 2009, 2013, 2014 |
| EVO.ST | 2017-10-31 | 2022-01-31 | 27 | 2017, 2018, 2020, 2021, 2022 |
| PANW | 2015-06-30 | 2023-11-30 | 27 | 2015, 2016, 2022, 2023 |
| HTHT | 2016-11-30 | 2019-03-29 | 27 | 2016, 2017, 2018, 2019 |
| AVGO | 2014-11-28 | 2017-01-31 | 24 | 2014, 2015, 2016, 2017 |
| PLTR | 2024-10-31 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| TDG | 2008-11-28 | 2024-05-31 | 24 | 2008, 2009, 2010, 2012, 2013, 2020, 2024 |
| AXON | 2013-07-31 | 2020-01-31 | 24 | 2013, 2014, 2015, 2019, 2020 |
| FTAI | 2023-12-29 | 2026-02-27 | 23 | 2023, 2024, 2025, 2026 |
| MELI | 2010-12-31 | 2021-01-29 | 23 | 2010, 2011, 2017, 2018, 2019, 2020, 2021 |
| ILMN | 2008-11-28 | 2015-02-27 | 23 | 2008, 2009, 2014, 2015 |
| PNDORA.CO | 2014-03-31 | 2016-06-30 | 23 | 2014, 2015, 2016 |
| ERF.PA | 2012-05-31 | 2014-02-28 | 22 | 2012, 2013, 2014 |
| LOTB.BR | 2008-12-31 | 2023-10-31 | 22 | 2008, 2009, 2010, 2016, 2017, 2022, 2023 |
| APP | 2024-11-29 | 2026-07-31 | 21 | 2024, 2025, 2026 |
| TEAM | 2018-08-31 | 2020-05-29 | 21 | 2018, 2019, 2020 |
| FTNT | 2012-06-29 | 2023-03-31 | 21 | 2012, 2018, 2019, 2022, 2023 |
| CMG | 2010-11-30 | 2012-06-29 | 20 | 2010, 2011, 2012 |
| TWLO | 2019-04-30 | 2020-11-30 | 20 | 2019, 2020 |
| CRDO | 2025-02-28 | 2026-10-30 | 19 | 2025, 2026 |
| AAPL | 2008-11-28 | 2012-10-31 | 18 | 2008, 2009, 2010, 2011, 2012 |
| NEM.DE | 2015-10-30 | 2017-05-31 | 18 | 2015, 2016, 2017 |
| FFIV | 2010-03-31 | 2011-11-30 | 18 | 2010, 2011 |
| URI | 2013-03-29 | 2024-05-31 | 18 | 2013, 2014, 2023, 2024 |
| MNST | 2012-01-31 | 2016-04-29 | 17 | 2012, 2015, 2016 |
| VEEV | 2017-05-31 | 2020-06-30 | 17 | 2017, 2018, 2019, 2020 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |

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
| NVDA | 2016 | 2007-12-31 | 2014-11-28 | +47558% |
| AMD | 2018 | 2010-08-31 | 2018-07-31 | +3443% |
| AVGO | 2016 | 2010-06-30 | 2010-10-29 | +27658% |
| ANET | 2017 | 2015-03-31 | 2015-08-31 | +4921% |
| NFLX | 2015 | 2007-12-31 | 2008-02-29 | +29583% |
| TSLA | 2020 | 2014-05-30 | 2014-06-30 | +2961% |
| SMCI | 2023 | 2008-01-31 | 2014-05-30 | +5426% |
| PLTR | 2024 | 2021-08-31 | 2023-05-31 | +1347% |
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
| VRT | 2023 | 2023-12-29 | 2023-12-29 | +686% |
| FIX | 2023 | 2008-07-31 | 2008-08-29 | +16242% |
| PWR | 2022 | 2008-08-29 | 2008-08-29 | +2407% |
| CLS.TO | 2024 | 2025-07-31 | 2025-07-31 | +135% |
| SHOP.TO | 2017 | 2016-03-31 | 2017-01-31 | +3461% |
| MELI | 2017 | 2008-08-29 | 2009-08-31 | +8471% |
| LLY | 2023 | 2009-10-30 | 2009-12-31 | +6102% |
| ASML | 2017 | not in universe/prices | | |
| 2330.TW | 2020 | not in universe/prices | | |
| RHM.DE | 2023 | 2010-11-30 | 2010-12-31 | +3933% |
| SAP | 2024 | not in universe/prices | | |
| HOOD | 2025 | 2024-08-30 | 2025-02-28 | +204% |
| CVNA | 2024 | 2021-08-31 | 2021-08-31 | +46% |
| RDDT | 2025 | 2025-01-31 | 2025-12-31 | +13% |
| NET | 2020 | 2020-06-30 | 2020-09-30 | +916% |
| TTD | 2019 | not in universe/prices | | |
| ENPH | 2020 | not in universe/prices | | |
| CELH | 2023 | not in universe/prices | | |
| DECK | 2023 | not in universe/prices | | |
| ORLY | 2015 | 2009-10-30 | 2010-05-31 | +3070% |
| MA | 2015 | 2007-12-31 | 2007-12-31 | +3409% |
| ADBE | 2016 | 2007-12-31 | 2012-01-31 | +2124% |
| ISRG | 2018 | 2007-12-31 | 2007-12-31 | +1601% |
| MSFT | 2016 | 2007-12-31 | 2007-12-31 | +2091% |

## 6. Data coverage

- FMP symbols requested: 967; with income statements: 966; with ≥ 40 quarters (10y): 863; median first quarter: 2000-03-31; median earnings rows: 84
- Tickers with usable quarters: 966; median quarters per ticker: 84; earliest usable quarter overall: 1985-01-31

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
