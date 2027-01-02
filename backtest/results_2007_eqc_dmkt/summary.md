# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-02 07:54 UTC · 229 month-ends 2007-12-31 → 2026-12-31 · 1255 tickers with prices · 1349 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 15906 | +0.6% | +1.7% | +3.4% | +7.1% | 49% | +19.2% | +1.3% |
| 2 | 16522 | +0.2% | +0.7% | +1.5% | +3.5% | 48% | +15.6% | -2.4% |
| 3 | 16677 | +0.3% | +0.7% | +1.3% | +2.9% | 49% | +15.0% | -3.0% |
| 4 | 16927 | +0.2% | +1.0% | +1.7% | +3.4% | 50% | +15.5% | -2.5% |
| 5 | 17038 | +0.3% | +0.9% | +1.8% | +4.1% | 51% | +16.2% | -1.8% |
| 6 | 16997 | +0.5% | +1.3% | +2.7% | +5.6% | 53% | +17.7% | -0.2% |
| 7 | 16887 | +0.5% | +1.3% | +2.8% | +6.3% | 53% | +18.4% | +0.4% |
| 8 | 16948 | +0.6% | +1.9% | +3.8% | +7.4% | 54% | +19.6% | +1.6% |
| 9 | 16728 | +0.6% | +1.8% | +4.0% | +8.3% | 55% | +20.4% | +2.4% |
| 10 | 16385 | +0.8% | +2.5% | +5.1% | +10.2% | 56% | +22.3% | +4.4% |

Top decile minus bottom decile, 12M excess return: **+3.1 pp**; rank correlation of decile vs 12M excess: **0.71**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 156732 | 13.5% | 3.3% | 5.7% |
| Score decile 10 | 15435 | 18.8% | 5.1% | 7.7% |
| Score decile 1 | 14897 | 16.3% | 5.0% | 7.2% |
| Score top quintile ∩ buy state | 11036 | 18.2% | 5.1% | 6.8% |
| Score top decile ∩ buy state | 5738 | 19.7% | 6.3% | 7.8% |
| Financials lane top decile ∩ buy state | 884 | 15.3% | 1.8% | 5.2% |
| Current gates proxy | 13974 | 16.7% | 5.2% | 8.8% |
| Inflection (buy state + accelerating growth) | 18465 | 16.2% | 4.4% | 6.2% |
| Score top quintile ∩ buy state OR Inflection | 23966 | 16.0% | 4.0% | 5.8% |
| Buy state, any score (all tickers) | 61174 | 13.3% | 3.3% | 5.8% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +11.7% / 60% (n=9650)
- 2020–22: +3.6% / 49% (n=2773)
- 2023–26: +11.7% / 51% (n=3012)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 88723 | +0.7% / +0.3% | 51% | +2.0% / +0.8% | 52% | +7.3% / +1.4% | 52% | +0.1% | +0.3% |
| Caution | 42035 | +0.3% / +0.1% | 50% | +0.7% / -0.1% | 50% | +3.2% / -0.7% | 49% | -0.0% | -1.3% |
| Ignition | 22 | +1.8% / +1.4% | 59% | +2.1% / -4.0% | 41% | +17.7% / +0.8% | 50% | +1.5% | +13.9% |
| Pullback-buy | 450 | +0.5% / -0.2% | 49% | +2.0% / -0.2% | 49% | +8.2% / +0.3% | 51% | +0.3% | +3.9% |
| Breakout | 8034 | +0.3% / -0.1% | 50% | +0.8% / -0.4% | 49% | +6.0% / +0.4% | 51% | -0.1% | +2.1% |
| Confirmed trend | 56909 | +0.4% / +0.0% | 50% | +1.1% / -0.0% | 50% | +5.8% / +0.5% | 51% | +0.1% | +2.0% |
| Base | 61780 | +0.1% / -0.1% | 50% | +0.4% / -0.3% | 49% | +2.1% / -0.6% | 49% | -0.2% | -1.7% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 9315 | +0.9% | +2.7% | +11.6% | 59% |
| Caution | 5232 | +0.4% | +1.9% | +7.8% | 54% |
| Pullback-buy | 94 | +2.7% | +2.9% | +10.1% | 57% |
| Breakout | 1418 | +0.5% | +1.4% | +9.3% | 54% |
| Confirmed trend | 10079 | +0.8% | +2.4% | +10.1% | 55% |
| Base | 7023 | +0.6% | +1.3% | +6.1% | 55% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2007-12-31 → 2026-11-30 (228 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +10.4% | +20.5% | 0.58 | -37.1% | 50% | 5 |
| Financials lane: top quintile ∩ Buy state | +10.4% | +18.3% | 0.63 | -35.7% | 55% | 9 |
| Score top decile | +18.5% | +20.2% | 0.95 | -49.9% | 66% | 72 |
| Score top quintile ∩ Buy state | +17.3% | +19.0% | 0.94 | -46.0% | 64% | 52 |
| Score top decile ∩ Buy state | +19.7% | +20.3% | 1.00 | -47.6% | 64% | 27 |
| Score top decile ∩ Confirmed trend | +20.9% | +20.5% | 1.04 | -44.1% | 64% | 24 |
| Buy state only (all tickers) | +12.7% | +15.9% | 0.84 | -47.6% | 67% | 286 |
| Inflection (buy state + accelerating growth) | +14.6% | +17.8% | 0.86 | -49.5% | 64% | 86 |
| Score top quintile ∩ Buy state OR Inflection | +14.3% | +17.4% | 0.86 | -49.5% | 64% | 111 |
| Current gates proxy (beat≥2Q, rev≥20%) | +20.0% | +21.3% | 0.97 | -55.6% | 64% | 68 |
| 12-1 momentum top decile (all) | +19.4% | +21.3% | 0.95 | -52.4% | 68% | 113 |
| Scored universe (equal weight) | +14.9% | +17.3% | 0.90 | -45.4% | 67% | 729 |
| All tickers (equal weight) | +13.5% | +17.6% | 0.82 | -49.1% | 65% | 1126 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +22.8% | +17.4% | 1.27 | -23.6% | 61% | 27 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +23.5% | +17.7% | 1.29 | -23.5% | 60% | 24 |
| Score top decile + NDX storm-warning regime | +20.5% | +16.0% | 1.25 | -20.5% | 60% | 72 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +18.1% | +15.4% | 1.17 | -19.0% | 59% | 86 |
| Scored universe (equal weight) + NDX storm-warning regime | +16.0% | +13.7% | 1.16 | -18.2% | 61% | 729 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +23.0% | +17.6% | 1.27 | -21.3% | 61% | 27 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +23.7% | +17.9% | 1.28 | -21.3% | 60% | 24 |
| Score top decile + NDX storm-warning, all-or-nothing | +20.7% | +16.2% | 1.25 | -19.9% | 60% | 72 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +18.1% | +15.5% | 1.16 | -20.3% | 59% | 86 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +16.0% | +13.9% | 1.14 | -22.8% | 61% | 729 |
| S&P 500 | +8.7% | +15.6% | 0.62 | -47.5% | 63% |  |
| S&P 500 + NDX storm-warning regime | +11.0% | +12.7% | 0.89 | -19.1% | 57% |  |
| MSCI ACWI (ETF) | +8.1% | +16.5% | 0.55 | -51.7% | 62% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **2480** across 1010 tickers (1901 episodes in names with fundamentals). Median gain 175%, median length 606 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 2480 | 92% | **73%** | 41% | 44% |
| Technical buy state (any) | with fundamentals | 1901 | 94% | **76%** | 43% | 45% |
| Score top quintile | with fundamentals | 1901 | 50% | **40%** | 32% |  |
| Score top quintile ∩ buy state | with fundamentals | 1901 | 43% | **29%** | 16% | 31% |
| Current gates proxy | with fundamentals | 1901 | 31% | **20%** | 14% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 1901 | 72% | **50%** | 26% | 36% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 1901 | 77% | **55%** | 29% | 38% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=2431): median drawdown from peak when the state first turned Caution/Exit **-18%**; median worst drawdown in the 12 months after the peak -38%; episodes with no Caution/Exit within the sample: 2%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2008 | 327 | 24% | 33% | 40% | 65% |
| 2009 | 127 | 20% | 35% | 44% | 58% |
| 2010 | 30 | 33% | 43% | 47% | 67% |
| 2011 | 40 | 28% | 57% | 60% | 75% |
| 2012 | 113 | 31% | 50% | 55% | 89% |
| 2013 | 38 | 42% | 39% | 50% | 89% |
| 2014 | 18 | 39% | 44% | 61% | 94% |
| 2015 | 26 | 50% | 81% | 88% | 96% |
| 2016 | 102 | 30% | 66% | 69% | 87% |
| 2017 | 37 | 46% | 70% | 76% | 86% |
| 2018 | 31 | 68% | 90% | 94% | 100% |
| 2019 | 66 | 53% | 65% | 74% | 88% |
| 2020 | 445 | 18% | 45% | 48% | 70% |
| 2021 | 10 | 10% | 40% | 40% | 50% |
| 2022 | 141 | 49% | 66% | 70% | 79% |
| 2023 | 91 | 38% | 67% | 71% | 89% |
| 2024 | 103 | 40% | 72% | 80% | 91% |
| 2025 | 137 | 15% | 52% | 55% | 85% |
| 2026 | 19 | 0% | 0% | 0% | 5% |

**The 25 largest episodes (names with fundamentals):**

| Ticker | Start | Peak | Gain | Score+state flag | Captured | Inflection flag | Captured | Union caught | Exit drawdown |
|---|---|---|---:|---|---:|---|---:|---|---:|
| 5803.T | 2020-03-12 | 2026-05-13 | +12901% | 2025-02-28 | 5% | 2021-08-31 | 44% | yes | -40% |
| 267260.KS | 2019-09-27 | 2026-05-07 | +12843% | 2024-01-31 | 9% | 2022-07-29 | 37% | yes | -28% |
| ESLT.TA | 2010-03-25 | 2011-04-04 | +8352% | – |  | 2011-03-31 | 0% | no | -99% |
| 298040.KS | 2022-07-13 | 2026-05-07 | +8326% | 2025-02-28 | 12% | 2023-05-31 | 64% | yes | -47% |
| SHOP.TO | 2016-01-13 | 2021-11-19 | +7789% | 2017-01-31 | 42% | 2016-07-29 | 63% | yes | -20% |
| SMCI | 2020-03-18 | 2024-03-13 | +7335% | 2022-08-31 | 24% | 2021-02-26 | 48% | yes | -34% |
| FIX | 2020-03-16 | 2026-06-22 | +6683% | 2021-01-29 | 56% | 2021-01-29 | 56% | yes | -25% |
| SNDK | 2025-02-13 | 2026-06-25 | +6386% | 2026-05-29 | 1% | 2026-01-30 | 5% | yes | -48% |
| 285A.T | 2024-12-18 | 2026-06-22 | +6359% | 2026-05-29 | 1% | 2026-02-27 | 6% | yes | -57% |
| DIM.PA | 2012-03-22 | 2021-09-10 | +5991% | 2013-07-31 | 43% | 2015-10-30 | 17% | yes | -16% |
| TDG | 2008-10-27 | 2020-01-23 | +5776% | 2009-08-31 | 57% | 2009-08-31 | 57% | yes | -51% |
| VIPS | 2012-03-23 | 2015-04-10 | +5355% | 2013-03-29 | 17% | 2013-03-29 | 17% | yes | -26% |
| 402340.KS | 2023-03-15 | 2026-06-22 | +4614% | 2024-05-31 | 47% | 2024-05-31 | 47% | yes | -43% |
| FICO | 2008-11-19 | 2020-12-17 | +4596% | 2016-07-29 | 7% | 2012-01-31 | 30% | yes | -15% |
| CLS.TO | 2022-08-26 | 2026-06-02 | +4284% | 2025-07-31 | 3% | 2024-04-30 | 23% | yes | -30% |
| REGN | 2009-02-27 | 2015-08-05 | +4057% | 2012-10-31 | 8% | 2009-07-31 | 66% | yes | -21% |
| VRT | 2022-06-13 | 2026-05-14 | +3915% | 2023-10-31 | 22% | 2023-04-28 | 62% | yes | -36% |
| GMAB.CO | 2011-09-13 | 2017-09-08 | +3615% | 2014-11-28 | 10% | 2012-08-31 | 47% | yes | -14% |
| APP | 2022-09-21 | 2025-12-22 | +3370% | 2024-02-29 | 33% | 2023-07-31 | 66% | yes | -36% |
| CVNA | 2017-04-28 | 2021-08-10 | +3234% | – |  | 2018-04-30 | 41% | yes | -18% |
| SE | 2018-03-14 | 2021-10-19 | +3191% | 2019-08-30 | 33% | 2019-02-28 | 50% | yes | -22% |
| 000660.KS | 2023-03-15 | 2026-06-22 | +3132% | 2025-06-30 | 25% | 2023-10-31 | 69% | yes | -37% |
| CRDO | 2022-05-10 | 2026-06-22 | +3111% | 2025-06-30 | 7% | 2023-01-31 | 53% | yes | -32% |
| 196170.KQ | 2017-03-08 | 2020-09-02 | +3022% | 2020-02-28 | 14% | 2017-10-31 | 78% | yes | -36% |
| RKLB | 2023-10-11 | 2026-05-27 | +3010% | 2025-12-31 | 4% | 2024-09-30 | 48% | yes | -32% |
| CSU.TO | 2008-10-27 | 2015-07-29 | +2944% | 2009-06-30 | 60% | 2010-05-31 | 42% | yes | -10% |
| NEM.DE | 2012-07-26 | 2020-06-03 | +2906% | 2012-12-31 | 78% | – |  | yes | 1% |
| 000150.KS | 2022-09-28 | 2026-06-01 | +2799% | – |  | 2025-07-31 | 9% | yes | -34% |
| 010120.KS | 2022-08-05 | 2026-05-07 | +2716% | – |  | 2023-04-28 | 88% | yes | -41% |
| 2382.HK | 2013-11-08 | 2018-06-12 | +2650% | 2014-06-30 | 57% | 2014-06-30 | 57% | yes | -25% |

## 7. Daily cadence — buy the day the confirmation prints (vs acting at month-ends)

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.


**Universe: core list + fintech add-on** (financials-lane names in the pooled growth top 5% with quality above the bottom quarter join the list; exclusions kept).

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +19.8% | -38.7% | 2026-11-23 | 1.12 | 2403 | 37% | +6.6% | -2.4% | 6% | 0% | 53 / 94 | 33.0 | 58 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +19.3% | -36.3% | 2026-11-23 | 1.12 | 2403 | 37% | +6.6% | -2.4% | 6% | 0% | 53 / 94 | 33.0 | 58 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +20.2% | -29.4% | 2026-11-23 | 1.17 | 2131 | 38% | +7.1% | -2.2% | 6% | 0% | 68 / 101 | 31.7 | 58 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +21.3% | -30.9% | 2026-11-20 | 1.17 | 1415 | 43% | +10.3% | -2.6% | 9% | 0% | 102 / 142 | 29.7 | 58 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +20.8% | -28.2% | 2026-11-20 | 1.19 | 1415 | 43% | +10.3% | -2.6% | 9% | 0% | 102 / 142 | 29.7 | 58 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +19.5% | -26.6% | 2018-12-24 | 1.14 | 1287 | 43% | +8.7% | -2.8% | 8% | 0% | 103 / 142 | 27.2 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +21.9% | -30.1% | 2026-11-20 | 1.18 | 1180 | 46% | +12.7% | -1.6% | 10% | 1% | 126 / 169 | 29.5 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +21.3% | -28.4% | 2018-12-24 | 1.20 | 1180 | 46% | +12.7% | -1.6% | 10% | 1% | 126 / 169 | 29.5 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +20.8% | -28.5% | 2018-12-24 | 1.17 | 1180 | 47% | +12.6% | -1.4% | 10% | 1% | 126 / 169 | 29.5 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +19.4% | -28.6% | 2018-12-24 | 1.12 | 1124 | 45% | +9.9% | -2.3% | 9% | 1% | 119 / 161 | 26.8 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +20.8% | -29.2% | 2018-12-24 | 1.23 | 1429 | 46% | +12.4% | -1.7% | 10% | 1% | 128 / 173 | 36.4 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +20.8% | -29.2% | 2018-12-24 | 1.24 | 1492 | 46% | +12.5% | -1.6% | 11% | 1% | 129 / 174 | 38.4 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +20.9% | -26.2% | 2011-10-03 | 1.25 | 1159 | 49% | +26.2% | -0.8% | 14% | 4% | 184 / 314 | 53.6 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +21.6% | -26.3% | 2026-11-20 | 1.26 | 1089 | 47% | +22.4% | -1.3% | 13% | 3% | 157 / 270 | 43.4 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +21.9% | -30.8% | 2011-11-25 | 1.22 | 1176 | 46% | +14.4% | -1.6% | 11% | 2% | 132 / 186 | 32.3 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +22.2% | -29.5% | 2018-12-24 | 1.24 | 1181 | 46% | +14.6% | -1.6% | 11% | 2% | 131 / 183 | 31.9 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +22.7% | -28.5% | 2018-12-24 | 1.26 | 1196 | 46% | +15.6% | -1.8% | 11% | 2% | 132 / 183 | 32.3 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +19.2% | -28.1% | 2018-12-24 | 1.22 | 1180 | 46% | +12.7% | -1.6% | 10% | 1% | 126 / 169 | 29.5 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +17.0% | -30.4% | 2019-03-04 | 1.14 | 1180 | 46% | +12.7% | -1.6% | 10% | 1% | 126 / 169 | 29.5 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +18.1% | -30.5% | 2022-05-09 | 1.10 | 1180 | 46% | +12.7% | -1.6% | 10% | 1% | 126 / 169 | 29.5 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +18.6% | -51.3% | 2009-03-20 | 0.94 | 1180 | 46% | +12.7% | -1.6% | 10% | 1% | 126 / 169 | 29.5 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +18.1% | -27.3% | 2018-12-24 | 1.12 | 1219 | 48% | +8.4% | -0.9% | 8% | 1% | 102 / 147 | 26.4 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +19.8% | -27.2% | 2018-12-24 | 1.17 | 1195 | 46% | +10.6% | -1.6% | 10% | 1% | 117 / 163 | 28.7 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +21.3% | -27.4% | 2011-11-25 | 1.20 | 1006 | 44% | +12.1% | -2.8% | 9% | 1% | 112 / 159 | 23.6 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +20.7% | -28.4% | 2018-12-24 | 1.20 | 1153 | 46% | +12.4% | -1.7% | 10% | 1% | 126 / 169 | 28.8 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +21.3% | -28.5% | 2023-02-24 | 1.22 | 1055 | 45% | +12.9% | -2.3% | 10% | 1% | 125 / 168 | 26.2 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +21.0% | -29.9% | 2018-12-24 | 1.21 | 958 | 45% | +12.8% | -2.4% | 11% | 1% | 122 / 167 | 23.7 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +18.7% | -29.3% | 2023-10-27 | 1.09 | 791 | 45% | +11.4% | -2.1% | 9% | 1% | 119 / 165 | 19.3 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +23.6% | -27.1% | 2018-12-24 | 1.30 | 1427 | 46% | +14.2% | -1.7% | 11% | 1% | 117 / 161 | 33.9 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +23.2% | -27.2% | 2018-12-24 | 1.28 | 1427 | 47% | +13.9% | -1.5% | 11% | 1% | 117 / 161 | 33.9 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +16.3% | -26.2% | 2011-11-25 | 1.08 | 1180 | 46% | +12.7% | -1.6% | 10% | 1% | 126 / 169 | 29.5 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +18.1% | -28.0% | 2011-11-25 | 1.14 | 1180 | 46% | +12.7% | -1.6% | 10% | 1% | 126 / 169 | 29.5 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +16.5% | -26.2% | 2022-02-18 | 1.06 | 1180 | 46% | +12.7% | -1.6% | 10% | 1% | 126 / 169 | 29.5 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +17.9% | -26.1% | 2019-01-16 | 1.13 | 1180 | 46% | +12.7% | -1.6% | 10% | 1% | 126 / 169 | 29.5 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +27.9% | -31.2% | 2023-10-27 | 1.30 | 1180 | 46% | +12.7% | -1.6% | 10% | 1% | 126 / 169 | 29.5 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +23.3% | -28.4% | 2018-12-24 | 1.22 | 1180 | 46% | +12.7% | -1.6% | 10% | 1% | 126 / 169 | 29.5 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +22.6% | -28.4% | 2018-12-24 | 1.22 | 1180 | 46% | +12.7% | -1.6% | 10% | 1% | 126 / 169 | 29.5 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +21.0% | -28.4% | 2018-12-24 | 1.20 | 1325 | 46% | +13.3% | -1.9% | 10% | 1% | 115 / 161 | 30.9 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +21.8% | -28.4% | 2018-12-24 | 1.23 | 1325 | 46% | +13.3% | -1.9% | 10% | 1% | 115 / 161 | 30.9 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +24.9% | -28.4% | 2018-12-24 | 1.32 | 1325 | 46% | +13.3% | -1.9% | 10% | 1% | 115 / 161 | 30.9 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +22.5% | -28.4% | 2018-12-24 | 1.25 | 1325 | 46% | +13.3% | -1.9% | 10% | 1% | 115 / 161 | 30.9 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +25.6% | -28.4% | 2018-12-24 | 1.33 | 1325 | 46% | +13.3% | -1.9% | 10% | 1% | 115 / 161 | 30.9 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +25.8% | -28.4% | 2018-12-24 | 1.34 | 1325 | 46% | +13.3% | -1.9% | 10% | 1% | 115 / 161 | 30.9 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +21.9% | -28.4% | 2018-12-24 | 1.23 | 1349 | 46% | +13.1% | -1.4% | 10% | 1% | 107 / 153 | 30.2 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +24.9% | -28.9% | 2020-04-03 | 1.32 | 1349 | 46% | +13.1% | -1.4% | 10% | 1% | 107 / 153 | 30.2 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +25.7% | -30.2% | 2020-04-03 | 1.33 | 1349 | 46% | +13.1% | -1.4% | 10% | 1% | 107 / 153 | 30.2 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +25.9% | -29.8% | 2020-04-03 | 1.34 | 1349 | 46% | +13.1% | -1.4% | 10% | 1% | 107 / 153 | 30.2 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +22.3% | -28.6% | 2023-03-13 | 1.20 | 1231 | 44% | +12.4% | -2.4% | 10% | 1% | 126 / 169 | 30.0 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +27.3% | -28.6% | 2023-03-13 | 1.34 | 1231 | 44% | +12.4% | -2.4% | 10% | 1% | 126 / 169 | 30.0 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +26.2% | -28.4% | 2018-12-24 | 1.34 | 1180 | 46% | +12.7% | -1.6% | 10% | 1% | 126 / 169 | 29.5 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +22.9% | -31.2% | 2023-10-27 | 1.17 | 1180 | 46% | +12.7% | -1.6% | 10% | 1% | 126 / 169 | 29.5 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +25.1% | -32.7% | 2023-10-27 | 1.20 | 1180 | 46% | +12.7% | -1.6% | 10% | 1% | 126 / 169 | 29.5 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +20.8% | -30.3% | 2023-02-24 | 1.17 | 1180 | 46% | +12.7% | -1.6% | 10% | 1% | 126 / 169 | 29.5 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +21.9% | -31.2% | 2023-10-27 | 1.11 | 1180 | 46% | +12.7% | -1.6% | 10% | 1% | 126 / 169 | 29.5 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +23.5% | -31.2% | 2023-10-27 | 1.16 | 1180 | 46% | +12.7% | -1.6% | 10% | 1% | 126 / 169 | 29.5 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +23.0% | -30.9% | 2023-10-27 | 1.19 | 1180 | 46% | +12.7% | -1.6% | 10% | 1% | 126 / 169 | 29.5 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +27.9% | -30.9% | 2023-10-27 | 1.33 | 1180 | 46% | +12.7% | -1.6% | 10% | 1% | 126 / 169 | 29.5 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +30.2% | -32.4% | 2023-10-27 | 1.35 | 1180 | 46% | +12.7% | -1.6% | 10% | 1% | 126 / 169 | 29.5 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +26.0% | -28.4% | 2018-12-24 | 1.33 | 1180 | 46% | +12.7% | -1.6% | 10% | 1% | 126 / 169 | 29.5 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +26.9% | -30.9% | 2023-10-27 | 1.27 | 1180 | 46% | +12.7% | -1.6% | 10% | 1% | 126 / 169 | 29.5 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +28.6% | -30.9% | 2023-10-27 | 1.31 | 1180 | 46% | +12.7% | -1.6% | 10% | 1% | 126 / 169 | 29.5 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +25.8% | -30.9% | 2023-10-27 | 1.25 | 1180 | 46% | +12.7% | -1.6% | 10% | 1% | 126 / 169 | 29.5 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +27.1% | -30.9% | 2023-10-27 | 1.28 | 1180 | 46% | +12.7% | -1.6% | 10% | 1% | 126 / 169 | 29.5 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +27.8% | -30.9% | 2023-10-27 | 1.30 | 1180 | 46% | +12.7% | -1.6% | 10% | 1% | 126 / 169 | 29.5 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +28.2% | -30.9% | 2023-10-27 | 1.31 | 1180 | 46% | +12.7% | -1.6% | 10% | 1% | 126 / 169 | 29.5 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm, 2x in V windows | +28.5% | -27.1% | 2018-12-24 | 1.43 | 1427 | 46% | +14.2% | -1.7% | 11% | 1% | 117 / 161 | 33.9 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +31.0% | -30.9% | 2023-10-27 | 1.39 | 1427 | 46% | +14.2% | -1.7% | 11% | 1% | 117 / 161 | 33.9 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed [executed one close later] | +29.6% | -31.9% | 2023-10-27 | 1.33 | 1427 | 47% | +13.9% | -1.5% | 11% | 1% | 117 / 161 | 33.9 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm, 2x in V windows | +28.7% | -27.1% | 2018-12-24 | 1.43 | 1414 | 47% | +15.3% | -1.3% | 11% | 1% | 123 / 166 | 34.6 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +31.3% | -30.8% | 2023-10-27 | 1.39 | 1414 | 47% | +15.3% | -1.3% | 11% | 1% | 123 / 166 | 34.6 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm, 2x in V windows | +28.5% | -28.4% | 2018-12-24 | 1.40 | 1377 | 47% | +15.3% | -1.6% | 11% | 1% | 129 / 173 | 35.1 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +31.1% | -30.8% | 2023-10-27 | 1.37 | 1377 | 47% | +15.3% | -1.6% | 11% | 1% | 129 / 173 | 35.1 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm, 2x in V windows | +28.3% | -29.7% | 2026-11-20 | 1.39 | 1414 | 46% | +15.1% | -1.7% | 11% | 1% | 128 / 171 | 35.7 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +30.9% | -30.8% | 2023-10-27 | 1.36 | 1414 | 46% | +15.1% | -1.7% | 11% | 1% | 128 / 171 | 35.7 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +28.7% | -30.9% | 2023-10-27 | 1.34 | 1427 | 46% | +14.2% | -1.7% | 11% | 1% | 117 / 161 | 33.9 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book [executed one close later] | +27.7% | -31.9% | 2023-10-27 | 1.30 | 1427 | 47% | +13.9% | -1.5% | 11% | 1% | 117 / 161 | 33.9 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +29.6% | -30.9% | 2023-10-27 | 1.36 | 1427 | 46% | +14.2% | -1.7% | 11% | 1% | 117 / 161 | 33.9 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book [executed one close later] | +28.4% | -31.9% | 2023-10-27 | 1.31 | 1427 | 47% | +13.9% | -1.5% | 11% | 1% | 117 / 161 | 33.9 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +30.3% | -30.9% | 2023-10-27 | 1.38 | 1427 | 46% | +14.2% | -1.7% | 11% | 1% | 117 / 161 | 33.9 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book [executed one close later] | +29.2% | -31.9% | 2023-10-27 | 1.33 | 1427 | 47% | +13.9% | -1.5% | 11% | 1% | 117 / 161 | 33.9 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +30.6% | -30.9% | 2023-10-27 | 1.39 | 1427 | 46% | +14.2% | -1.7% | 11% | 1% | 117 / 161 | 33.9 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +29.6% | -31.9% | 2023-10-27 | 1.34 | 1427 | 47% | +13.9% | -1.5% | 11% | 1% | 117 / 161 | 33.9 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +22.3% | -32.6% | 2026-11-20 | 1.21 | 1364 | 47% | +13.4% | -1.1% | 10% | 1% | 129 / 172 | 34.5 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +21.7% | -29.3% | 2018-12-24 | 1.24 | 1364 | 47% | +13.4% | -1.1% | 10% | 1% | 129 / 172 | 34.5 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +20.9% | -27.7% | 2018-12-24 | 1.22 | 1369 | 46% | +11.4% | -1.6% | 9% | 0% | 121 / 162 | 32.7 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +19.5% | -48.4% | 2009-03-20 | 0.98 | 1364 | 47% | +13.4% | -1.1% | 10% | 1% | 129 / 172 | 34.5 | 58 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +29.3% | -29.3% | 2018-12-24 | 1.35 | 1364 | 47% | +13.4% | -1.1% | 10% | 1% | 129 / 172 | 34.5 | 58 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +20.7% | -36.2% | 2026-12-15 | 1.10 | 1060 | 45% | +11.2% | -2.3% | 9% | 1% | 118 / 159 | 24.8 | 58 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +20.3% | -32.9% | 2026-11-20 | 1.12 | 1060 | 45% | +11.2% | -2.3% | 9% | 1% | 118 / 159 | 24.8 | 58 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +20.9% | -31.4% | 2026-12-17 | 1.14 | 991 | 46% | +10.8% | -1.5% | 10% | 1% | 118 / 158 | 23.3 | 58 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +22.9% | -29.1% | 2026-11-20 | 1.22 | 1194 | 49% | +15.1% | -0.3% | 11% | 1% | 152 / 192 | 33.9 | 58 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +22.4% | -26.7% | 2018-12-24 | 1.25 | 1194 | 49% | +15.1% | -0.3% | 11% | 1% | 152 / 192 | 33.9 | 58 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +22.1% | -28.6% | 2018-12-24 | 1.22 | 1208 | 48% | +13.7% | -0.5% | 11% | 1% | 123 / 179 | 32.1 | 58 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +20.1% | -26.7% | 2018-12-24 | 1.25 | 1194 | 49% | +15.1% | -0.3% | 11% | 1% | 152 / 192 | 33.9 | 58 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +17.5% | -27.9% | 2019-02-13 | 1.15 | 1194 | 49% | +15.1% | -0.3% | 11% | 1% | 152 / 192 | 33.9 | 58 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +18.8% | -31.9% | 2008-10-27 | 1.11 | 1194 | 49% | +15.1% | -0.3% | 11% | 1% | 152 / 192 | 33.9 | 58 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +19.8% | -55.0% | 2008-10-27 | 0.96 | 1194 | 49% | +15.1% | -0.3% | 11% | 1% | 152 / 192 | 33.9 | 58 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit | drift | storm | +26.6% | -36.4% | 2026-11-23 | 1.22 | 1201 | 36% | +7.7% | -2.8% | 7% | 0% | 50 / 92 | 16.1 | 27 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +25.5% | -34.2% | 2026-11-23 | 1.22 | 1201 | 36% | +7.7% | -2.8% | 7% | 0% | 50 / 92 | 16.1 | 27 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.3% | -32.4% | 2026-11-25 | 1.24 | 1043 | 38% | +8.4% | -2.5% | 7% | 0% | 69 / 100 | 15.4 | 27 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.9% | -33.1% | 2023-02-22 | 1.26 | 680 | 44% | +13.3% | -2.5% | 11% | 0% | 98 / 139 | 14.0 | 27 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.2% | -32.2% | 2023-02-22 | 1.28 | 680 | 44% | +13.3% | -2.5% | 11% | 0% | 98 / 139 | 14.0 | 27 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.5% | -31.1% | 2023-03-13 | 1.21 | 604 | 44% | +10.6% | -2.7% | 10% | 0% | 99 / 139 | 12.5 | 27 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.2% | -30.7% | 2023-02-22 | 1.26 | 566 | 48% | +16.0% | -1.2% | 13% | 2% | 127 / 167 | 14.0 | 27 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.6% | -29.6% | 2023-02-22 | 1.29 | 566 | 48% | +16.0% | -1.2% | 13% | 2% | 127 / 167 | 14.0 | 27 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +27.0% | -30.2% | 2023-02-22 | 1.26 | 566 | 48% | +16.2% | -1.1% | 12% | 2% | 127 / 167 | 14.0 | 27 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.0% | -29.6% | 2023-03-13 | 1.22 | 531 | 45% | +12.2% | -2.3% | 11% | 1% | 118 / 156 | 12.3 | 27 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.1% | -29.6% | 2023-02-22 | 1.27 | 566 | 48% | +16.0% | -1.2% | 13% | 2% | 127 / 167 | 14.0 | 27 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.5% | -32.8% | 2019-03-04 | 1.14 | 566 | 48% | +16.0% | -1.2% | 13% | 2% | 127 / 167 | 14.0 | 27 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.8% | -33.2% | 2009-07-06 | 1.20 | 566 | 48% | +16.0% | -1.2% | 13% | 2% | 127 / 167 | 14.0 | 27 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +26.1% | -53.6% | 2009-03-20 | 1.10 | 566 | 48% | +16.0% | -1.2% | 13% | 2% | 127 / 167 | 14.0 | 27 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.3% | -28.4% | 2011-10-03 | 1.40 | 815 | 48% | +17.8% | -0.9% | 13% | 1% | 113 / 157 | 18.9 | 27 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.2% | -28.2% | 2025-04-07 | 1.39 | 815 | 49% | +17.5% | -0.8% | 13% | 1% | 113 / 157 | 18.9 | 27 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +38.3% | -30.3% | 2023-10-26 | 1.47 | 815 | 48% | +17.8% | -0.9% | 13% | 1% | 113 / 157 | 18.9 | 27 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +37.3% | -30.0% | 2023-10-26 | 1.44 | 815 | 49% | +17.5% | -0.8% | 13% | 1% | 113 / 157 | 18.9 | 27 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.5% | -28.8% | 2018-12-24 | 1.29 | 690 | 47% | +16.1% | -1.9% | 13% | 2% | 127 / 169 | 17.2 | 27 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.4% | -28.1% | 2018-12-24 | 1.30 | 690 | 47% | +16.1% | -1.9% | 13% | 2% | 127 / 169 | 17.2 | 27 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.8% | -27.8% | 2023-03-13 | 1.28 | 694 | 46% | +13.3% | -2.4% | 11% | 1% | 118 / 157 | 16.0 | 27 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.9% | -32.6% | 2023-03-13 | 1.16 | 530 | 46% | +15.0% | -1.5% | 11% | 1% | 116 / 158 | 12.4 | 27 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.1% | -31.8% | 2023-03-13 | 1.16 | 530 | 46% | +15.0% | -1.5% | 11% | 1% | 116 / 158 | 12.4 | 27 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.2% | -31.6% | 2016-04-05 | 1.14 | 492 | 48% | +13.7% | -0.9% | 12% | 1% | 117 / 157 | 11.5 | 27 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | drift | storm | +29.5% | -28.9% | 2023-03-13 | 1.32 | 600 | 50% | +19.7% | -0.1% | 14% | 2% | 152 / 192 | 17.3 | 27 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +28.3% | -27.8% | 2023-03-13 | 1.33 | 600 | 50% | +19.7% | -0.1% | 14% | 2% | 152 / 192 | 17.3 | 27 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.9% | -30.8% | 2023-03-13 | 1.31 | 609 | 48% | +17.6% | -0.6% | 13% | 1% | 123 / 176 | 16.0 | 27 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.8% | -27.9% | 2018-12-24 | 1.30 | 600 | 50% | +19.7% | -0.1% | 14% | 2% | 152 / 192 | 17.3 | 27 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.1% | -31.0% | 2019-02-13 | 1.17 | 600 | 50% | +19.7% | -0.1% | 14% | 2% | 152 / 192 | 17.3 | 27 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +23.7% | -35.7% | 2008-10-27 | 1.20 | 600 | 50% | +19.7% | -0.1% | 14% | 2% | 152 / 192 | 17.3 | 27 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +25.5% | -59.8% | 2008-10-27 | 1.08 | 600 | 50% | +19.7% | -0.1% | 14% | 2% | 152 / 192 | 17.3 | 27 |
| Db6x3.Q75x50.Dn30 | daily | Caution/Exit | drift | storm | +25.8% | -36.7% | 2026-11-23 | 1.17 | 1066 | 36% | +7.1% | -3.1% | 7% | 0% | 49 / 89 | 13.9 | 23 |
| Db6x3.Q75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +24.9% | -34.3% | 2026-11-23 | 1.17 | 1066 | 36% | +7.1% | -3.1% | 7% | 0% | 49 / 89 | 13.9 | 23 |
| Db6x3.Q75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.5% | -32.2% | 2026-11-25 | 1.19 | 927 | 38% | +7.8% | -2.6% | 7% | 0% | 67 / 98 | 13.4 | 23 |
| Db6x3.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.1% | -33.1% | 2023-02-22 | 1.23 | 591 | 45% | +13.4% | -2.2% | 12% | 1% | 98 / 137 | 12.0 | 23 |
| Db6x3.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.4% | -32.1% | 2023-02-22 | 1.25 | 591 | 45% | +13.4% | -2.2% | 12% | 1% | 98 / 137 | 12.0 | 23 |
| Db6x3.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.1% | -30.5% | 2023-02-24 | 1.16 | 527 | 44% | +10.8% | -2.4% | 11% | 0% | 99 / 137 | 10.8 | 23 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +29.0% | -31.0% | 2023-02-22 | 1.25 | 491 | 47% | +16.0% | -1.3% | 14% | 2% | 128 / 167 | 12.1 | 23 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.4% | -29.8% | 2023-02-22 | 1.29 | 491 | 47% | +16.0% | -1.3% | 14% | 2% | 128 / 167 | 12.1 | 23 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +27.8% | -30.5% | 2023-02-22 | 1.25 | 491 | 48% | +16.1% | -1.4% | 13% | 2% | 128 / 167 | 12.1 | 23 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.0% | -29.3% | 2023-02-24 | 1.19 | 458 | 45% | +12.2% | -2.2% | 12% | 1% | 122 / 156 | 10.6 | 23 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.1% | -29.8% | 2023-02-22 | 1.27 | 491 | 47% | +16.0% | -1.3% | 14% | 2% | 128 / 167 | 12.1 | 23 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.5% | -33.4% | 2019-03-04 | 1.15 | 491 | 47% | +16.0% | -1.3% | 14% | 2% | 128 / 167 | 12.1 | 23 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +24.7% | -35.9% | 2009-07-06 | 1.20 | 491 | 47% | +16.0% | -1.3% | 14% | 2% | 128 / 167 | 12.1 | 23 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +26.9% | -55.0% | 2009-07-06 | 1.10 | 491 | 47% | +16.0% | -1.3% | 14% | 2% | 128 / 167 | 12.1 | 23 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.4% | -30.6% | 2011-10-03 | 1.37 | 742 | 47% | +17.1% | -1.3% | 13% | 1% | 110 / 153 | 16.7 | 23 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +29.9% | -28.8% | 2025-04-07 | 1.34 | 742 | 48% | +16.8% | -1.2% | 13% | 1% | 110 / 153 | 16.7 | 23 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +37.6% | -30.6% | 2011-10-03 | 1.44 | 742 | 47% | +17.1% | -1.3% | 13% | 1% | 110 / 153 | 16.7 | 23 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +36.1% | -29.7% | 2023-10-26 | 1.39 | 742 | 48% | +16.8% | -1.2% | 13% | 1% | 110 / 153 | 16.7 | 23 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.6% | -29.3% | 2023-02-22 | 1.23 | 604 | 46% | +15.2% | -2.4% | 13% | 2% | 129 / 170 | 15.1 | 23 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.0% | -28.1% | 2018-12-24 | 1.27 | 604 | 46% | +15.2% | -2.4% | 13% | 2% | 129 / 170 | 15.1 | 23 |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.5% | -28.2% | 2023-02-24 | 1.21 | 607 | 45% | +12.7% | -2.6% | 11% | 1% | 119 / 158 | 14.1 | 23 |
| Db6x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.6% | -32.1% | 2023-02-24 | 1.09 | 463 | 46% | +13.9% | -1.8% | 11% | 1% | 117 / 155 | 10.7 | 23 |
| Db6x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.1% | -31.1% | 2023-02-24 | 1.10 | 463 | 46% | +13.9% | -1.8% | 11% | 1% | 117 / 155 | 10.7 | 23 |
| Db6x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.9% | -32.8% | 2016-04-05 | 1.12 | 435 | 48% | +13.2% | -0.7% | 12% | 1% | 119 / 155 | 10.2 | 23 |
| Db6x3.Q75x50.Dn30 | month-end | Caution/Exit | drift | storm | +30.4% | -30.3% | 2023-03-13 | 1.32 | 527 | 47% | +18.2% | -1.2% | 13% | 2% | 151 / 188 | 14.8 | 23 |
| Db6x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +29.3% | -29.1% | 2023-03-13 | 1.34 | 527 | 47% | +18.2% | -1.2% | 13% | 2% | 151 / 188 | 14.8 | 23 |
| Db6x3.Q75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.4% | -32.3% | 2023-03-13 | 1.27 | 536 | 47% | +15.5% | -1.2% | 12% | 2% | 122 / 172 | 13.7 | 23 |
| Db6x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.9% | -28.8% | 2018-12-24 | 1.32 | 527 | 47% | +18.2% | -1.2% | 13% | 2% | 151 / 188 | 14.8 | 23 |
| Db6x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.3% | -32.1% | 2019-02-21 | 1.20 | 527 | 47% | +18.2% | -1.2% | 13% | 2% | 151 / 188 | 14.8 | 23 |
| Db6x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +25.0% | -33.9% | 2008-10-27 | 1.23 | 527 | 47% | +18.2% | -1.2% | 13% | 2% | 151 / 188 | 14.8 | 23 |
| Db6x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +26.9% | -57.3% | 2008-10-27 | 1.12 | 527 | 47% | +18.2% | -1.2% | 13% | 2% | 151 / 188 | 14.8 | 23 |
| Db7x3.Q75x50.Dn30 | daily | Caution/Exit | drift | storm | +27.6% | -36.6% | 2026-11-23 | 1.25 | 1129 | 35% | +7.6% | -3.1% | 7% | 0% | 47 / 89 | 14.7 | 25 |
| Db7x3.Q75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +26.4% | -34.3% | 2026-11-23 | 1.23 | 1129 | 35% | +7.6% | -3.1% | 7% | 0% | 47 / 89 | 14.7 | 25 |
| Db7x3.Q75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.9% | -32.2% | 2026-11-25 | 1.25 | 975 | 38% | +8.3% | -2.6% | 7% | 0% | 68 / 98 | 14.1 | 25 |
| Db7x3.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.0% | -33.2% | 2023-02-22 | 1.27 | 628 | 44% | +13.2% | -2.5% | 11% | 0% | 98 / 137 | 12.7 | 25 |
| Db7x3.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.3% | -32.1% | 2023-02-22 | 1.29 | 628 | 44% | +13.2% | -2.5% | 11% | 0% | 98 / 137 | 12.7 | 25 |
| Db7x3.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.2% | -30.5% | 2023-02-24 | 1.17 | 557 | 43% | +10.3% | -2.8% | 10% | 0% | 99 / 136 | 11.4 | 25 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.8% | -31.0% | 2023-02-22 | 1.25 | 518 | 47% | +16.3% | -1.4% | 13% | 2% | 128 / 168 | 12.9 | 25 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.2% | -30.4% | 2011-10-03 | 1.29 | 518 | 47% | +16.3% | -1.4% | 13% | 2% | 128 / 168 | 12.9 | 25 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +27.4% | -30.5% | 2023-02-22 | 1.25 | 518 | 47% | +16.4% | -1.7% | 13% | 2% | 128 / 168 | 12.9 | 25 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -29.3% | 2023-02-24 | 1.18 | 484 | 45% | +11.7% | -2.3% | 11% | 1% | 121 / 157 | 11.3 | 25 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.7% | -29.8% | 2023-02-22 | 1.26 | 518 | 47% | +16.3% | -1.4% | 13% | 2% | 128 / 168 | 12.9 | 25 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.0% | -33.2% | 2019-03-04 | 1.14 | 518 | 47% | +16.3% | -1.4% | 13% | 2% | 128 / 168 | 12.9 | 25 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +24.3% | -35.9% | 2009-07-06 | 1.20 | 518 | 47% | +16.3% | -1.4% | 13% | 2% | 128 / 168 | 12.9 | 25 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +26.7% | -55.0% | 2009-07-06 | 1.10 | 518 | 47% | +16.3% | -1.4% | 13% | 2% | 128 / 168 | 12.9 | 25 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.5% | -31.3% | 2011-10-03 | 1.38 | 766 | 48% | +17.9% | -0.9% | 13% | 1% | 114 / 156 | 17.6 | 25 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.0% | -28.0% | 2009-07-06 | 1.35 | 766 | 48% | +17.6% | -1.1% | 13% | 1% | 114 / 156 | 17.6 | 25 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +37.9% | -31.3% | 2011-10-03 | 1.44 | 766 | 48% | +17.9% | -0.9% | 13% | 1% | 114 / 156 | 17.6 | 25 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +36.6% | -29.8% | 2023-10-26 | 1.40 | 766 | 48% | +17.6% | -1.1% | 13% | 1% | 114 / 156 | 17.6 | 25 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +29.5% | -28.8% | 2018-12-24 | 1.30 | 633 | 46% | +16.6% | -2.6% | 13% | 2% | 127 / 170 | 15.9 | 25 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.4% | -28.1% | 2018-12-24 | 1.33 | 633 | 46% | +16.6% | -2.6% | 13% | 2% | 127 / 170 | 15.9 | 25 |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +27.1% | -27.3% | 2023-02-24 | 1.28 | 639 | 45% | +13.4% | -2.6% | 12% | 1% | 119 / 157 | 14.8 | 25 |
| Db7x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.6% | -32.1% | 2023-02-24 | 1.16 | 492 | 45% | +15.0% | -2.2% | 11% | 1% | 113 / 155 | 11.2 | 25 |
| Db7x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.6% | -31.1% | 2023-02-24 | 1.15 | 492 | 45% | +15.0% | -2.2% | 11% | 1% | 113 / 155 | 11.2 | 25 |
| Db7x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.9% | -32.8% | 2016-04-05 | 1.16 | 459 | 47% | +13.4% | -1.5% | 12% | 1% | 116 / 153 | 10.6 | 25 |
| Db7x3.Q75x50.Dn30 | month-end | Caution/Exit | drift | storm | +31.5% | -29.6% | 2023-03-13 | 1.36 | 557 | 48% | +19.1% | -0.6% | 14% | 2% | 151 / 191 | 15.9 | 25 |
| Db7x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +30.3% | -28.4% | 2023-03-13 | 1.38 | 557 | 48% | +19.1% | -0.6% | 14% | 2% | 151 / 191 | 15.9 | 25 |
| Db7x3.Q75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +30.0% | -31.4% | 2023-03-13 | 1.33 | 565 | 47% | +16.7% | -1.2% | 13% | 2% | 122 / 174 | 14.6 | 25 |
| Db7x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.7% | -28.8% | 2018-12-24 | 1.36 | 557 | 48% | +19.1% | -0.6% | 14% | 2% | 151 / 191 | 15.9 | 25 |
| Db7x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.9% | -32.2% | 2019-02-21 | 1.23 | 557 | 48% | +19.1% | -0.6% | 14% | 2% | 151 / 191 | 15.9 | 25 |
| Db7x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +25.8% | -33.9% | 2008-10-27 | 1.26 | 557 | 48% | +19.1% | -0.6% | 14% | 2% | 151 / 191 | 15.9 | 25 |
| Db7x3.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +27.7% | -57.4% | 2008-10-27 | 1.14 | 557 | 48% | +19.1% | -0.6% | 14% | 2% | 151 / 191 | 15.9 | 25 |
| Db8x4.Q75x50.Dn25 | daily | Caution/Exit | drift | storm | +27.5% | -35.6% | 2026-11-20 | 1.25 | 1128 | 36% | +8.2% | -2.8% | 8% | 0% | 52 / 93 | 15.5 | 25 |
| Db8x4.Q75x50.Dn25 | daily | Caution/Exit | monthly EW | storm | +26.4% | -33.2% | 2026-11-20 | 1.25 | 1128 | 36% | +8.2% | -2.8% | 8% | 0% | 52 / 93 | 15.5 | 25 |
| Db8x4.Q75x50.Dn25 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +27.1% | -32.3% | 2026-11-20 | 1.27 | 980 | 38% | +9.0% | -2.4% | 8% | 0% | 73 / 102 | 14.7 | 25 |
| Db8x4.Q75x50.Dn25 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.6% | -32.9% | 2023-02-22 | 1.29 | 636 | 44% | +13.8% | -2.2% | 12% | 0% | 100 / 143 | 13.4 | 25 |
| Db8x4.Q75x50.Dn25 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.9% | -31.8% | 2023-02-22 | 1.31 | 636 | 44% | +13.8% | -2.2% | 12% | 0% | 100 / 143 | 13.4 | 25 |
| Db8x4.Q75x50.Dn25 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.0% | -31.2% | 2023-03-13 | 1.23 | 566 | 44% | +11.3% | -2.5% | 10% | 0% | 101 / 143 | 12.0 | 25 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.3% | -30.5% | 2023-02-22 | 1.26 | 530 | 48% | +16.6% | -0.8% | 13% | 2% | 128 / 171 | 13.4 | 25 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.8% | -29.2% | 2023-02-22 | 1.30 | 530 | 48% | +16.6% | -0.8% | 13% | 2% | 128 / 171 | 13.4 | 25 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +27.3% | -29.6% | 2023-03-13 | 1.28 | 530 | 49% | +16.8% | -0.8% | 13% | 2% | 128 / 171 | 13.4 | 25 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.9% | -28.5% | 2023-02-24 | 1.22 | 494 | 46% | +12.9% | -1.9% | 11% | 1% | 122 / 161 | 11.8 | 25 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.4% | -29.2% | 2023-02-22 | 1.28 | 530 | 48% | +16.6% | -0.8% | 13% | 2% | 128 / 171 | 13.4 | 25 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.7% | -33.4% | 2019-03-04 | 1.16 | 530 | 48% | +16.6% | -0.8% | 13% | 2% | 128 / 171 | 13.4 | 25 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.8% | -34.4% | 2009-07-06 | 1.20 | 530 | 48% | +16.6% | -0.8% | 13% | 2% | 128 / 171 | 13.4 | 25 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +26.0% | -55.4% | 2009-03-20 | 1.09 | 530 | 48% | +16.6% | -0.8% | 13% | 2% | 128 / 171 | 13.4 | 25 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.2% | -28.4% | 2011-10-03 | 1.40 | 785 | 48% | +17.9% | -0.8% | 13% | 1% | 114 / 158 | 18.4 | 25 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.0% | -28.5% | 2025-04-07 | 1.38 | 785 | 49% | +17.6% | -0.6% | 13% | 1% | 114 / 158 | 18.4 | 25 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +37.8% | -30.7% | 2023-10-26 | 1.46 | 785 | 48% | +17.9% | -0.8% | 13% | 1% | 114 / 158 | 18.4 | 25 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +36.6% | -30.3% | 2023-10-26 | 1.41 | 785 | 49% | +17.6% | -0.6% | 13% | 1% | 114 / 158 | 18.4 | 25 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +29.1% | -29.5% | 2023-03-13 | 1.30 | 650 | 47% | +17.2% | -1.9% | 14% | 2% | 130 / 172 | 16.5 | 25 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.0% | -28.1% | 2018-12-24 | 1.33 | 650 | 47% | +17.2% | -1.9% | 14% | 2% | 130 / 172 | 16.5 | 25 |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.9% | -28.5% | 2023-03-13 | 1.28 | 649 | 46% | +14.2% | -2.3% | 12% | 1% | 119 / 160 | 15.3 | 25 |
| Db8x4.Q75x50.Dn25 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.1% | -32.0% | 2023-03-13 | 1.14 | 503 | 46% | +15.1% | -1.5% | 11% | 1% | 117 / 160 | 12.0 | 25 |
| Db8x4.Q75x50.Dn25 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.6% | -31.0% | 2023-03-13 | 1.14 | 503 | 46% | +15.1% | -1.5% | 11% | 1% | 117 / 160 | 12.0 | 25 |
| Db8x4.Q75x50.Dn25 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.1% | -31.6% | 2016-04-05 | 1.14 | 468 | 48% | +14.2% | -0.9% | 12% | 1% | 118 / 160 | 11.2 | 25 |
| Db8x4.Q75x50.Dn25 | month-end | Caution/Exit | drift | storm | +29.6% | -30.2% | 2023-03-13 | 1.31 | 566 | 48% | +19.8% | -0.8% | 14% | 2% | 151 / 193 | 16.3 | 25 |
| Db8x4.Q75x50.Dn25 | month-end | Caution/Exit | monthly EW | storm | +28.3% | -28.8% | 2023-03-13 | 1.33 | 566 | 48% | +19.8% | -0.8% | 14% | 2% | 151 / 193 | 16.3 | 25 |
| Db8x4.Q75x50.Dn25 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.6% | -32.2% | 2023-03-13 | 1.29 | 573 | 47% | +17.5% | -1.2% | 13% | 1% | 123 / 177 | 15.2 | 25 |
| Db8x4.Q75x50.Dn25 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.9% | -28.4% | 2018-12-24 | 1.30 | 566 | 48% | +19.8% | -0.8% | 14% | 2% | 151 / 193 | 16.3 | 25 |
| Db8x4.Q75x50.Dn25 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.2% | -31.7% | 2019-02-21 | 1.18 | 566 | 48% | +19.8% | -0.8% | 14% | 2% | 151 / 193 | 16.3 | 25 |
| Db8x4.Q75x50.Dn25 | month-end | Caution/Exit | monthly EW | trend half | +23.6% | -36.5% | 2008-10-27 | 1.19 | 566 | 48% | +19.8% | -0.8% | 14% | 2% | 151 / 193 | 16.3 | 25 |
| Db8x4.Q75x50.Dn25 | month-end | Caution/Exit | monthly EW | none | +25.2% | -60.8% | 2008-10-27 | 1.07 | 566 | 48% | +19.8% | -0.8% | 14% | 2% | 151 / 193 | 16.3 | 25 |
| Db8x4.Q75x50.Dn22 | daily | Caution/Exit | drift | storm | +25.8% | -37.2% | 2026-11-20 | 1.18 | 1081 | 35% | +7.8% | -2.8% | 7% | 0% | 50 / 92 | 14.6 | 23 |
| Db8x4.Q75x50.Dn22 | daily | Caution/Exit | monthly EW | storm | +25.0% | -34.3% | 2026-11-20 | 1.18 | 1081 | 35% | +7.8% | -2.8% | 7% | 0% | 50 / 92 | 14.6 | 23 |
| Db8x4.Q75x50.Dn22 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.7% | -32.7% | 2026-11-20 | 1.21 | 938 | 38% | +8.4% | -2.5% | 7% | 0% | 70 / 100 | 13.9 | 23 |
| Db8x4.Q75x50.Dn22 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.5% | -31.1% | 2023-02-22 | 1.27 | 599 | 44% | +14.1% | -2.7% | 12% | 0% | 99 / 142 | 12.6 | 23 |
| Db8x4.Q75x50.Dn22 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.8% | -31.0% | 2023-02-22 | 1.29 | 599 | 44% | +14.1% | -2.7% | 12% | 0% | 99 / 142 | 12.6 | 23 |
| Db8x4.Q75x50.Dn22 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.9% | -29.4% | 2023-03-13 | 1.22 | 532 | 44% | +11.5% | -2.7% | 10% | 0% | 100 / 142 | 11.3 | 23 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.1% | -30.1% | 2023-02-22 | 1.24 | 497 | 48% | +17.0% | -0.8% | 13% | 2% | 127 / 171 | 12.6 | 23 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.5% | -29.6% | 2023-02-22 | 1.28 | 497 | 48% | +17.0% | -0.8% | 13% | 2% | 127 / 171 | 12.6 | 23 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +27.6% | -30.0% | 2023-02-22 | 1.28 | 497 | 49% | +17.3% | -0.8% | 13% | 1% | 127 / 171 | 12.6 | 23 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.5% | -29.9% | 2023-02-24 | 1.19 | 462 | 46% | +13.1% | -2.0% | 11% | 1% | 119 / 160 | 11.1 | 23 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.2% | -29.6% | 2023-02-22 | 1.26 | 497 | 48% | +17.0% | -0.8% | 13% | 2% | 127 / 171 | 12.6 | 23 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.5% | -33.8% | 2019-03-04 | 1.14 | 497 | 48% | +17.0% | -0.8% | 13% | 2% | 127 / 171 | 12.6 | 23 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.2% | -40.2% | 2009-07-06 | 1.17 | 497 | 48% | +17.0% | -0.8% | 13% | 2% | 127 / 171 | 12.6 | 23 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.8% | -61.5% | 2009-07-06 | 1.06 | 497 | 48% | +17.0% | -0.8% | 13% | 2% | 127 / 171 | 12.6 | 23 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +29.8% | -28.4% | 2011-10-03 | 1.37 | 744 | 48% | +18.1% | -0.8% | 13% | 1% | 112 / 157 | 17.4 | 23 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.1% | -29.2% | 2025-04-07 | 1.37 | 744 | 49% | +17.9% | -0.7% | 13% | 1% | 112 / 157 | 17.4 | 23 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +37.3% | -30.6% | 2023-10-26 | 1.43 | 744 | 48% | +18.1% | -0.8% | 13% | 1% | 112 / 157 | 17.4 | 23 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +36.7% | -30.4% | 2023-10-26 | 1.41 | 744 | 49% | +17.9% | -0.7% | 13% | 1% | 112 / 157 | 17.4 | 23 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.1% | -29.5% | 2023-03-13 | 1.23 | 619 | 46% | +16.0% | -2.0% | 14% | 1% | 128 / 171 | 15.8 | 23 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.7% | -28.2% | 2023-03-13 | 1.27 | 619 | 46% | +16.0% | -2.0% | 14% | 1% | 128 / 171 | 15.8 | 23 |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.3% | -29.0% | 2023-03-13 | 1.21 | 619 | 45% | +13.4% | -2.6% | 11% | 1% | 119 / 159 | 14.7 | 23 |
| Db8x4.Q75x50.Dn22 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.7% | -33.9% | 2023-03-13 | 1.08 | 476 | 45% | +14.6% | -2.3% | 11% | 1% | 114 / 159 | 11.3 | 23 |
| Db8x4.Q75x50.Dn22 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.3% | -33.4% | 2023-03-13 | 1.09 | 476 | 45% | +14.6% | -2.3% | 11% | 1% | 114 / 159 | 11.3 | 23 |
| Db8x4.Q75x50.Dn22 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.2% | -31.6% | 2016-04-05 | 1.10 | 442 | 47% | +13.9% | -1.5% | 12% | 1% | 117 / 159 | 10.5 | 23 |
| Db8x4.Q75x50.Dn22 | month-end | Caution/Exit | drift | storm | +28.2% | -30.6% | 2023-03-13 | 1.26 | 541 | 48% | +19.0% | -1.2% | 14% | 2% | 151 / 192 | 15.6 | 23 |
| Db8x4.Q75x50.Dn22 | month-end | Caution/Exit | monthly EW | storm | +27.3% | -29.2% | 2023-03-13 | 1.29 | 541 | 48% | +19.0% | -1.2% | 14% | 2% | 151 / 192 | 15.6 | 23 |
| Db8x4.Q75x50.Dn22 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.9% | -32.8% | 2023-03-13 | 1.26 | 549 | 47% | +16.4% | -1.6% | 12% | 1% | 123 / 175 | 14.4 | 23 |
| Db8x4.Q75x50.Dn22 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.8% | -28.6% | 2018-12-24 | 1.26 | 541 | 48% | +19.0% | -1.2% | 14% | 2% | 151 / 192 | 15.6 | 23 |
| Db8x4.Q75x50.Dn22 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.1% | -32.3% | 2019-02-21 | 1.13 | 541 | 48% | +19.0% | -1.2% | 14% | 2% | 151 / 192 | 15.6 | 23 |
| Db8x4.Q75x50.Dn22 | month-end | Caution/Exit | monthly EW | trend half | +22.6% | -36.8% | 2008-10-27 | 1.15 | 541 | 48% | +19.0% | -1.2% | 14% | 2% | 151 / 192 | 15.6 | 23 |
| Db8x4.Q75x50.Dn22 | month-end | Caution/Exit | monthly EW | none | +24.4% | -61.1% | 2008-10-27 | 1.04 | 541 | 48% | +19.0% | -1.2% | 14% | 2% | 151 / 192 | 15.6 | 23 |
| Db8x2.Q75x50.Dn30 | daily | Caution/Exit | drift | storm | +26.8% | -37.6% | 2026-11-25 | 1.20 | 1144 | 36% | +7.5% | -3.0% | 7% | 0% | 47 / 90 | 15.1 | 26 |
| Db8x2.Q75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +25.7% | -35.3% | 2026-11-25 | 1.19 | 1144 | 36% | +7.5% | -3.0% | 7% | 0% | 47 / 90 | 15.1 | 26 |
| Db8x2.Q75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.1% | -32.8% | 2026-11-25 | 1.20 | 989 | 38% | +8.2% | -2.5% | 7% | 0% | 68 / 99 | 14.4 | 26 |
| Db8x2.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.5% | -33.2% | 2023-02-22 | 1.24 | 648 | 44% | +13.3% | -2.7% | 11% | 0% | 98 / 137 | 13.1 | 26 |
| Db8x2.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.6% | -32.3% | 2023-02-22 | 1.25 | 648 | 44% | +13.3% | -2.7% | 11% | 0% | 98 / 137 | 13.1 | 26 |
| Db8x2.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.3% | -30.5% | 2023-02-24 | 1.17 | 574 | 44% | +10.6% | -2.7% | 10% | 0% | 99 / 136 | 11.8 | 26 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.7% | -31.1% | 2023-02-22 | 1.24 | 536 | 47% | +16.3% | -1.7% | 13% | 2% | 128 / 167 | 13.2 | 26 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.1% | -30.0% | 2023-02-22 | 1.28 | 536 | 47% | +16.3% | -1.7% | 13% | 2% | 128 / 167 | 13.2 | 26 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +27.1% | -30.5% | 2023-02-22 | 1.23 | 536 | 47% | +16.4% | -1.9% | 13% | 2% | 128 / 167 | 13.2 | 26 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.4% | -29.3% | 2023-02-24 | 1.20 | 503 | 45% | +12.2% | -2.6% | 11% | 1% | 119 / 156 | 11.6 | 26 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.9% | -30.0% | 2023-02-22 | 1.26 | 536 | 47% | +16.3% | -1.7% | 13% | 2% | 128 / 167 | 13.2 | 26 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.4% | -32.8% | 2019-03-04 | 1.15 | 536 | 47% | +16.3% | -1.7% | 13% | 2% | 128 / 167 | 13.2 | 26 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +24.5% | -35.9% | 2009-07-06 | 1.19 | 536 | 47% | +16.3% | -1.7% | 13% | 2% | 128 / 167 | 13.2 | 26 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +26.6% | -55.0% | 2009-07-06 | 1.09 | 536 | 47% | +16.3% | -1.7% | 13% | 2% | 128 / 167 | 13.2 | 26 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.8% | -28.0% | 2011-10-03 | 1.39 | 777 | 48% | +18.2% | -1.2% | 13% | 1% | 117 / 157 | 18.0 | 26 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.3% | -28.2% | 2025-04-07 | 1.35 | 777 | 48% | +17.9% | -1.1% | 14% | 1% | 117 / 157 | 18.0 | 26 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +38.9% | -30.0% | 2023-10-26 | 1.46 | 777 | 48% | +18.2% | -1.2% | 13% | 1% | 117 / 157 | 18.0 | 26 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +37.5% | -29.7% | 2023-10-26 | 1.41 | 777 | 48% | +17.9% | -1.1% | 14% | 1% | 117 / 157 | 18.0 | 26 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.4% | -29.7% | 2026-11-20 | 1.25 | 650 | 46% | +16.1% | -2.7% | 13% | 2% | 127 / 169 | 16.2 | 26 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.3% | -28.2% | 2018-12-24 | 1.26 | 650 | 46% | +16.1% | -2.7% | 13% | 2% | 127 / 169 | 16.2 | 26 |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.3% | -27.7% | 2026-12-16 | 1.22 | 657 | 45% | +13.0% | -2.7% | 11% | 1% | 118 / 156 | 15.1 | 26 |
| Db8x2.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +28.2% | -32.0% | 2026-11-25 | 1.17 | 500 | 46% | +14.8% | -2.1% | 11% | 1% | 113 / 155 | 11.4 | 26 |
| Db8x2.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +27.1% | -30.4% | 2023-02-24 | 1.16 | 500 | 46% | +14.8% | -2.1% | 11% | 1% | 113 / 155 | 11.4 | 26 |
| Db8x2.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +27.0% | -31.6% | 2016-04-05 | 1.15 | 463 | 48% | +13.4% | -1.0% | 11% | 1% | 114 / 153 | 10.7 | 26 |
| Db8x2.Q75x50.Dn30 | month-end | Caution/Exit | drift | storm | +29.6% | -30.7% | 2016-02-09 | 1.29 | 564 | 49% | +19.6% | -0.7% | 14% | 2% | 151 / 192 | 16.3 | 26 |
| Db8x2.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +28.3% | -29.9% | 2016-02-09 | 1.30 | 564 | 49% | +19.6% | -0.7% | 14% | 2% | 151 / 192 | 16.3 | 26 |
| Db8x2.Q75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.6% | -31.3% | 2023-03-13 | 1.27 | 573 | 48% | +17.5% | -0.9% | 13% | 2% | 123 / 175 | 15.1 | 26 |
| Db8x2.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.3% | -27.7% | 2018-12-24 | 1.29 | 564 | 49% | +19.6% | -0.7% | 14% | 2% | 151 / 192 | 16.3 | 26 |
| Db8x2.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.0% | -30.8% | 2019-02-13 | 1.19 | 564 | 49% | +19.6% | -0.7% | 14% | 2% | 151 / 192 | 16.3 | 26 |
| Db8x2.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +24.3% | -34.3% | 2008-10-27 | 1.19 | 564 | 49% | +19.6% | -0.7% | 14% | 2% | 151 / 192 | 16.3 | 26 |
| Db8x2.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +25.8% | -57.9% | 2008-10-27 | 1.07 | 564 | 49% | +19.6% | -0.7% | 14% | 2% | 151 / 192 | 16.3 | 26 |
| Db8x4.Q100x50.U75x100.Dn30 | daily | Caution/Exit | drift | storm | +25.9% | -37.1% | 2026-11-20 | 1.19 | 1094 | 35% | +6.9% | -2.9% | 7% | 0% | 50 / 91 | 14.7 | 24 |
| Db8x4.Q100x50.U75x100.Dn30 | daily | Caution/Exit | monthly EW | storm | +25.3% | -34.5% | 2026-11-20 | 1.20 | 1094 | 35% | +6.9% | -2.9% | 7% | 0% | 50 / 91 | 14.7 | 24 |
| Db8x4.Q100x50.U75x100.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.2% | -32.3% | 2026-11-20 | 1.21 | 961 | 37% | +7.3% | -2.6% | 7% | 0% | 68 / 98 | 14.0 | 24 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.8% | -26.9% | 2023-02-10 | 1.22 | 615 | 42% | +11.8% | -2.9% | 10% | 0% | 98 / 139 | 12.7 | 24 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.9% | -26.2% | 2023-02-10 | 1.26 | 615 | 42% | +11.8% | -2.9% | 10% | 0% | 98 / 139 | 12.7 | 24 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.4% | -27.0% | 2018-12-24 | 1.18 | 544 | 41% | +9.7% | -3.4% | 10% | 0% | 97 / 137 | 11.1 | 24 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.8% | -26.1% | 2023-02-10 | 1.27 | 514 | 48% | +15.5% | -0.7% | 12% | 1% | 126 / 167 | 12.9 | 24 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.7% | -25.4% | 2023-02-10 | 1.33 | 514 | 48% | +15.5% | -0.7% | 12% | 1% | 126 / 167 | 12.9 | 24 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +28.8% | -26.1% | 2025-04-07 | 1.33 | 514 | 49% | +15.6% | -0.6% | 12% | 1% | 126 / 167 | 12.9 | 24 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -27.7% | 2018-12-24 | 1.21 | 477 | 45% | +11.2% | -2.8% | 11% | 0% | 113 / 155 | 11.1 | 24 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.2% | -27.3% | 2018-12-24 | 1.31 | 514 | 48% | +15.5% | -0.7% | 12% | 1% | 126 / 167 | 12.9 | 24 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +21.5% | -33.4% | 2019-03-04 | 1.19 | 514 | 48% | +15.5% | -0.7% | 12% | 1% | 126 / 167 | 12.9 | 24 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.1% | -44.0% | 2009-06-03 | 1.16 | 514 | 48% | +15.5% | -0.7% | 12% | 1% | 126 / 167 | 12.9 | 24 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +23.8% | -69.6% | 2009-05-15 | 1.00 | 514 | 48% | +15.5% | -0.7% | 12% | 1% | 126 / 167 | 12.9 | 24 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.8% | -25.2% | 2011-11-25 | 1.41 | 761 | 48% | +17.6% | -0.8% | 13% | 1% | 110 / 155 | 17.6 | 24 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +31.0% | -26.8% | 2025-04-07 | 1.41 | 761 | 49% | +17.2% | -0.8% | 13% | 1% | 110 / 155 | 17.6 | 24 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.3% | -30.9% | 2023-10-27 | 1.49 | 761 | 48% | +17.6% | -0.8% | 13% | 1% | 110 / 155 | 17.6 | 24 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +38.2% | -31.5% | 2023-10-27 | 1.46 | 761 | 49% | +17.2% | -0.8% | 13% | 1% | 110 / 155 | 17.6 | 24 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.8% | -28.1% | 2026-11-20 | 1.29 | 631 | 48% | +15.8% | -1.4% | 13% | 1% | 130 / 171 | 16.1 | 24 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.1% | -26.2% | 2018-12-24 | 1.33 | 631 | 48% | +15.8% | -1.4% | 13% | 1% | 130 / 171 | 16.1 | 24 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.2% | -26.3% | 2026-11-20 | 1.26 | 638 | 46% | +12.4% | -2.2% | 11% | 1% | 118 / 157 | 14.9 | 24 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.6% | -31.2% | 2026-12-14 | 1.11 | 470 | 47% | +13.5% | -1.5% | 10% | 1% | 118 / 158 | 11.0 | 24 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.1% | -27.2% | 2026-12-14 | 1.12 | 470 | 47% | +13.5% | -1.5% | 10% | 1% | 118 / 158 | 11.0 | 24 |
| Db8x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.4% | -36.1% | 2019-01-14 | 1.05 | 438 | 48% | +11.7% | -1.3% | 10% | 1% | 118 / 155 | 10.1 | 24 |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | drift | storm | +29.0% | -28.1% | 2025-04-07 | 1.29 | 551 | 49% | +18.6% | -0.6% | 14% | 2% | 152 / 193 | 15.9 | 24 |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm | +28.1% | -26.0% | 2025-04-07 | 1.32 | 551 | 49% | +18.6% | -0.6% | 14% | 2% | 152 / 193 | 15.9 | 24 |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.5% | -28.0% | 2023-03-13 | 1.26 | 558 | 48% | +15.6% | -0.7% | 12% | 1% | 123 / 174 | 14.6 | 24 |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.4% | -26.2% | 2018-12-24 | 1.29 | 551 | 49% | +18.6% | -0.6% | 14% | 2% | 152 / 193 | 15.9 | 24 |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.5% | -31.9% | 2019-03-04 | 1.15 | 551 | 49% | +18.6% | -0.6% | 14% | 2% | 152 / 193 | 15.9 | 24 |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +23.2% | -39.8% | 2008-10-23 | 1.16 | 551 | 49% | +18.6% | -0.6% | 14% | 2% | 152 / 193 | 15.9 | 24 |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | none | +25.0% | -65.3% | 2008-10-23 | 1.03 | 551 | 49% | +18.6% | -0.6% | 14% | 2% | 152 / 193 | 15.9 | 24 |
| Db9x4.Q100x50.U75x100.Dn30 | daily | Caution/Exit | drift | storm | +24.1% | -37.0% | 2026-11-20 | 1.12 | 1161 | 35% | +6.6% | -2.8% | 6% | 0% | 51 / 92 | 15.6 | 26 |
| Db9x4.Q100x50.U75x100.Dn30 | daily | Caution/Exit | monthly EW | storm | +23.7% | -34.2% | 2026-11-20 | 1.13 | 1161 | 35% | +6.6% | -2.8% | 6% | 0% | 51 / 92 | 15.6 | 26 |
| Db9x4.Q100x50.U75x100.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.2% | -32.0% | 2026-11-20 | 1.11 | 1024 | 37% | +6.9% | -2.4% | 6% | 0% | 69 / 98 | 14.9 | 26 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.3% | -28.8% | 2011-12-21 | 1.16 | 661 | 42% | +11.4% | -2.8% | 10% | 0% | 99 / 139 | 13.6 | 26 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.4% | -28.4% | 2011-12-21 | 1.20 | 661 | 42% | +11.4% | -2.8% | 10% | 0% | 99 / 139 | 13.6 | 26 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.8% | -27.4% | 2020-04-09 | 1.12 | 590 | 41% | +9.3% | -3.4% | 9% | 0% | 98 / 136 | 12.0 | 26 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +26.9% | -28.0% | 2011-11-25 | 1.21 | 553 | 48% | +14.7% | -0.9% | 12% | 1% | 123 / 166 | 13.7 | 26 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.0% | -27.5% | 2011-11-25 | 1.26 | 553 | 48% | +14.7% | -0.9% | 12% | 1% | 123 / 166 | 13.7 | 26 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +27.0% | -25.9% | 2025-04-07 | 1.26 | 553 | 48% | +14.7% | -1.1% | 11% | 1% | 123 / 166 | 13.7 | 26 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.7% | -27.7% | 2018-12-24 | 1.14 | 517 | 44% | +10.6% | -2.9% | 10% | 0% | 112 / 153 | 11.9 | 26 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.8% | -27.3% | 2018-12-24 | 1.24 | 553 | 48% | +14.7% | -0.9% | 12% | 1% | 123 / 166 | 13.7 | 26 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.3% | -33.9% | 2019-03-04 | 1.13 | 553 | 48% | +14.7% | -0.9% | 12% | 1% | 123 / 166 | 13.7 | 26 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.5% | -44.0% | 2009-06-03 | 1.09 | 553 | 48% | +14.7% | -0.9% | 12% | 1% | 123 / 166 | 13.7 | 26 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +22.0% | -69.6% | 2009-05-15 | 0.94 | 553 | 48% | +14.7% | -0.9% | 12% | 1% | 123 / 166 | 13.7 | 26 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +29.7% | -27.9% | 2011-11-25 | 1.36 | 796 | 48% | +16.8% | -0.9% | 12% | 1% | 110 / 155 | 18.4 | 26 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +29.8% | -27.6% | 2025-04-07 | 1.36 | 796 | 48% | +16.5% | -0.9% | 12% | 1% | 110 / 155 | 18.4 | 26 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +37.9% | -32.1% | 2023-10-27 | 1.43 | 796 | 48% | +16.8% | -0.9% | 12% | 1% | 110 / 155 | 18.4 | 26 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +36.7% | -32.4% | 2023-10-27 | 1.40 | 796 | 48% | +16.5% | -0.9% | 12% | 1% | 110 / 155 | 18.4 | 26 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +26.7% | -27.4% | 2025-04-07 | 1.22 | 668 | 47% | +14.7% | -1.3% | 12% | 1% | 127 / 171 | 17.0 | 26 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.1% | -26.2% | 2018-12-24 | 1.25 | 668 | 47% | +14.7% | -1.3% | 12% | 1% | 127 / 171 | 17.0 | 26 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +24.2% | -26.1% | 2025-04-07 | 1.19 | 675 | 46% | +11.5% | -2.0% | 11% | 0% | 118 / 157 | 15.7 | 26 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.1% | -31.0% | 2026-12-14 | 1.04 | 505 | 46% | +12.8% | -1.5% | 10% | 1% | 118 / 159 | 11.8 | 26 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +23.7% | -27.9% | 2020-03-12 | 1.04 | 505 | 46% | +12.8% | -1.5% | 10% | 1% | 118 / 159 | 11.8 | 26 |
| Db9x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +21.8% | -36.3% | 2019-01-14 | 0.93 | 472 | 48% | +11.3% | -1.0% | 10% | 1% | 118 / 156 | 11.0 | 26 |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | drift | storm | +27.0% | -28.1% | 2025-04-07 | 1.23 | 587 | 49% | +17.6% | -0.5% | 13% | 2% | 151 / 193 | 17.0 | 26 |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm | +26.4% | -26.1% | 2025-04-07 | 1.26 | 587 | 49% | +17.6% | -0.5% | 13% | 2% | 151 / 193 | 17.0 | 26 |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +25.5% | -27.9% | 2023-03-13 | 1.19 | 591 | 48% | +14.9% | -0.7% | 12% | 1% | 123 / 175 | 15.5 | 26 |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.1% | -27.3% | 2018-12-24 | 1.23 | 587 | 49% | +17.6% | -0.5% | 13% | 2% | 151 / 193 | 17.0 | 26 |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.6% | -32.3% | 2019-03-04 | 1.11 | 587 | 49% | +17.6% | -0.5% | 13% | 2% | 151 / 193 | 17.0 | 26 |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +21.8% | -39.8% | 2008-10-23 | 1.11 | 587 | 49% | +17.6% | -0.5% | 13% | 2% | 151 / 193 | 17.0 | 26 |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | Caution/Exit | monthly EW | none | +23.2% | -65.3% | 2008-10-23 | 0.98 | 587 | 49% | +17.6% | -0.5% | 13% | 2% | 151 / 193 | 17.0 | 26 |
| S&P 500 | | | | | +8.7% | -53.9% | 2009-03-09 | 0.52 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db8x4.Q75x50.Dn30 | Db6x3.Q75x50.Dn30 | Db7x3.Q75x50.Dn30 | Db8x4.Q75x50.Dn25 | Db8x4.Q75x50.Dn22 | Db8x2.Q75x50.Dn30 | Db8x4.Q100x50.U75x100.Dn30 | Db9x4.Q100x50.U75x100.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -38.5% |
| 2009 | +27.9% | +24.3% | +10.5% | +10.8% | +24.3% | +22.3% | +22.7% | +27.8% | +27.4% | +23.5% |
| 2010 | +25.8% | +40.3% | +43.0% | +43.1% | +40.3% | +40.3% | +38.3% | +42.4% | +44.9% | +12.8% |
| 2011 | -7.4% | -5.4% | -8.0% | -8.8% | -5.4% | -5.4% | -3.1% | -8.5% | -9.4% | -0.0% |
| 2012 | +25.5% | +27.5% | +34.0% | +30.4% | +27.5% | +27.5% | +28.3% | +24.0% | +15.9% | +13.4% |
| 2013 | +40.8% | +53.8% | +54.3% | +54.7% | +53.8% | +53.8% | +60.3% | +49.1% | +50.0% | +29.6% |
| 2014 | +9.8% | +18.8% | +18.1% | +23.4% | +18.8% | +18.4% | +21.1% | +17.2% | +15.8% | +11.4% |
| 2015 | +18.3% | +27.0% | +25.9% | +26.0% | +27.0% | +26.0% | +25.8% | +26.1% | +20.6% | -0.7% |
| 2016 | +3.5% | +13.8% | +15.7% | +15.0% | +13.8% | +14.3% | +10.6% | +10.7% | +8.1% | +9.5% |
| 2017 | +57.4% | +85.2% | +88.4% | +90.4% | +86.2% | +86.9% | +84.4% | +71.9% | +72.2% | +19.4% |
| 2018 | +2.2% | +10.2% | +11.3% | +12.4% | +10.1% | +8.0% | +12.9% | +18.6% | +17.5% | -6.2% |
| 2019 | +50.9% | +47.1% | +52.7% | +52.2% | +47.8% | +42.6% | +49.8% | +39.5% | +34.3% | +28.9% |
| 2020 | +73.4% | +121.1% | +130.8% | +122.5% | +114.0% | +119.4% | +122.5% | +108.2% | +91.5% | +16.3% |
| 2021 | +37.6% | +46.0% | +45.8% | +44.4% | +46.9% | +44.7% | +40.7% | +72.6% | +72.8% | +26.9% |
| 2022 | -15.8% | -18.5% | -18.5% | -18.5% | -18.5% | -20.8% | -18.4% | -17.1% | -17.1% | -19.4% |
| 2023 | +19.1% | +30.5% | +33.7% | +33.9% | +32.7% | +33.6% | +34.3% | +42.6% | +40.7% | +24.2% |
| 2024 | +36.8% | +35.3% | +40.6% | +39.6% | +40.2% | +40.1% | +37.6% | +46.1% | +46.6% | +23.3% |
| 2025 | +31.7% | +20.3% | +20.0% | +20.7% | +18.5% | +18.3% | +21.0% | +19.1% | +23.5% | +16.4% |
| 2026 | +9.6% | +14.7% | +18.7% | +16.3% | +16.9% | +22.2% | +13.7% | +19.7% | +17.5% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db8x4.Q75x50.Dn30 | Db6x3.Q75x50.Dn30 | Db7x3.Q75x50.Dn30 | Db8x4.Q75x50.Dn25 | Db8x4.Q75x50.Dn22 | Db8x2.Q75x50.Dn30 | Db8x4.Q100x50.U75x100.Dn30 | Db9x4.Q100x50.U75x100.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -5.1% | -3.9% | -3.9% | -3.9% | -3.1% | -3.6% | -4.1% | -5.3% | -5.3% | -38.5% |
| 2009 | +25.6% | +23.7% | +44.1% | +45.3% | +23.7% | +23.7% | +21.9% | +23.7% | +23.8% | +23.5% |
| 2010 | +30.3% | +43.1% | +42.8% | +44.1% | +43.1% | +43.1% | +42.6% | +43.1% | +44.5% | +12.8% |
| 2011 | -3.5% | +11.8% | +12.9% | +12.8% | +11.8% | +11.8% | +12.7% | +13.0% | +5.9% | -0.0% |
| 2012 | +22.8% | +18.5% | +21.3% | +21.9% | +18.5% | +18.5% | +21.1% | +11.6% | +9.5% | +13.4% |
| 2013 | +42.6% | +51.7% | +53.2% | +56.7% | +51.7% | +51.7% | +55.5% | +48.6% | +49.3% | +29.6% |
| 2014 | +13.8% | +12.7% | +14.1% | +11.9% | +12.7% | +12.7% | +14.7% | +6.7% | +10.8% | +11.4% |
| 2015 | +20.5% | +21.7% | +18.5% | +18.4% | +21.7% | +20.9% | +19.8% | +23.7% | +20.7% | -0.7% |
| 2016 | +3.9% | +13.9% | +18.1% | +16.2% | +13.9% | +13.9% | +14.6% | +9.7% | +9.8% | +9.5% |
| 2017 | +53.5% | +80.1% | +81.3% | +81.6% | +80.0% | +81.2% | +83.2% | +69.1% | +67.6% | +19.4% |
| 2018 | -0.6% | +7.5% | +10.2% | +9.0% | +9.2% | +6.7% | +8.6% | +17.4% | +16.5% | -6.2% |
| 2019 | +56.9% | +57.9% | +58.2% | +60.9% | +58.9% | +60.9% | +56.5% | +54.8% | +51.0% | +28.9% |
| 2020 | +82.8% | +120.9% | +115.0% | +119.4% | +123.1% | +116.6% | +100.7% | +119.4% | +87.4% | +16.3% |
| 2021 | +32.7% | +34.8% | +35.4% | +36.7% | +31.9% | +33.3% | +33.6% | +45.2% | +45.2% | +26.9% |
| 2022 | -15.9% | -17.4% | -18.0% | -17.7% | -18.0% | -18.6% | -17.3% | -16.7% | -16.7% | -19.4% |
| 2023 | +18.1% | +34.6% | +33.7% | +36.2% | +34.7% | +29.9% | +34.4% | +42.0% | +42.9% | +24.2% |
| 2024 | +44.3% | +55.2% | +45.4% | +54.5% | +50.7% | +44.2% | +55.6% | +53.4% | +50.8% | +23.3% |
| 2025 | +35.2% | +27.3% | +24.3% | +28.1% | +23.1% | +17.7% | +31.7% | +26.0% | +26.0% | +16.4% |
| 2026 | +11.5% | +7.4% | +9.7% | +7.4% | +12.4% | +14.2% | +7.8% | +9.1% | +9.7% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db8x4.Q75x50.Dn30 | Db6x3.Q75x50.Dn30 | Db7x3.Q75x50.Dn30 | Db8x4.Q75x50.Dn25 | Db8x4.Q75x50.Dn22 | Db8x2.Q75x50.Dn30 | Db8x4.Q100x50.U75x100.Dn30 | Db9x4.Q100x50.U75x100.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -38.5% |
| 2009 | +27.9% | +24.2% | +10.5% | +10.6% | +24.2% | +22.4% | +22.9% | +28.0% | +27.5% | +23.5% |
| 2010 | +25.8% | +39.6% | +42.7% | +42.6% | +39.6% | +39.6% | +38.3% | +41.7% | +44.6% | +12.8% |
| 2011 | -7.7% | -4.9% | -6.7% | -7.4% | -4.9% | -4.9% | -2.5% | -8.7% | -9.9% | -0.0% |
| 2012 | +25.4% | +28.0% | +34.3% | +30.7% | +28.0% | +28.0% | +28.7% | +23.7% | +15.7% | +13.4% |
| 2013 | +42.4% | +57.9% | +58.3% | +59.4% | +57.9% | +57.9% | +65.5% | +50.0% | +50.7% | +29.6% |
| 2014 | +13.2% | +29.2% | +29.0% | +34.2% | +29.2% | +28.7% | +30.8% | +27.2% | +24.4% | +11.4% |
| 2015 | +19.4% | +30.0% | +29.9% | +30.6% | +30.0% | +29.6% | +29.2% | +28.7% | +22.7% | -0.7% |
| 2016 | +1.9% | +11.7% | +12.9% | +12.2% | +11.7% | +12.0% | +7.3% | +8.5% | +5.9% | +9.5% |
| 2017 | +58.9% | +86.8% | +89.8% | +91.7% | +87.9% | +88.4% | +86.5% | +73.7% | +74.1% | +19.4% |
| 2018 | +1.6% | +11.2% | +11.2% | +13.3% | +11.0% | +9.2% | +14.0% | +19.1% | +17.9% | -6.2% |
| 2019 | +50.2% | +44.4% | +49.2% | +49.1% | +44.7% | +39.1% | +46.8% | +36.9% | +31.8% | +28.9% |
| 2020 | +76.4% | +130.0% | +136.5% | +128.4% | +121.0% | +126.5% | +130.6% | +113.7% | +97.0% | +16.3% |
| 2021 | +38.1% | +44.0% | +43.3% | +41.9% | +44.5% | +42.6% | +38.7% | +68.6% | +68.7% | +26.9% |
| 2022 | -16.0% | -19.1% | -19.1% | -19.1% | -19.0% | -21.1% | -19.0% | -17.4% | -17.4% | -19.4% |
| 2023 | +17.9% | +28.4% | +32.2% | +31.9% | +30.3% | +31.7% | +32.3% | +40.9% | +39.1% | +24.2% |
| 2024 | +38.7% | +34.8% | +39.9% | +38.9% | +39.5% | +39.6% | +37.1% | +43.0% | +43.1% | +23.3% |
| 2025 | +31.3% | +17.7% | +17.3% | +17.8% | +15.6% | +15.1% | +18.3% | +16.8% | +21.0% | +16.4% |
| 2026 | +14.8% | +14.5% | +18.8% | +16.1% | +16.9% | +22.0% | +13.5% | +18.5% | +16.2% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +17.9% | +61.2% | +108.3% | +18.1% | +69.0% |  | +54.9% |
| G15.Q75.G67 | daily | monthly EW | storm | +17.6% | +60.9% | +105.0% | +19.3% | +65.8% |  | +53.7% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +21.6% | +65.3% | +122.1% | +17.8% | +64.2% |  | +58.2% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +21.4% | +65.8% | +117.1% | +18.1% | +61.2% |  | +56.7% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +24.1% | +61.4% | +116.0% | +18.8% | +72.6% |  | +58.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +23.8% | +62.0% | +112.5% | +20.0% | +68.9% |  | +57.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +17.4% | +59.2% | +110.7% | +20.0% | +67.6% |  | +55.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +24.4% | +62.5% | +110.6% | +20.8% | +61.8% |  | +56.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +24.4% | +63.0% | +111.3% | +21.3% | +60.3% |  | +56.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +21.9% | +61.7% | +104.4% | +22.6% | +58.5% |  | +53.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +24.2% | +61.3% | +109.5% | +24.7% | +63.6% |  | +56.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +22.8% | +65.8% | +125.7% | +22.4% | +72.7% |  | +61.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +22.8% | +64.4% | +123.9% | +22.4% | +68.0% |  | +60.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +23.0% | +69.0% | +126.1% | +20.3% | +68.1% |  | +61.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +22.6% | +42.8% | +84.2% | +17.3% | +54.4% |  | +44.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +21.4% | +25.5% | +59.3% | +14.6% | +40.6% |  | +32.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +24.7% | +47.4% | +96.5% | +23.1% | +59.3% |  | +50.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +27.6% | +72.1% | +141.0% | +32.2% | +79.6% |  | +70.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +20.9% | +32.9% | +73.1% | +15.0% | +46.3% |  | +37.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +22.9% | +38.2% | +87.1% | +21.9% | +44.1% |  | +42.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +24.0% | +32.9% | +70.4% | +17.3% | +46.3% |  | +38.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +23.8% | +36.5% | +86.5% | +14.8% | +41.7% |  | +40.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +51.0% | +104.2% | +192.5% | +15.6% | +107.1% |  | +94.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +34.4% | +76.2% | +128.4% | +15.3% | +78.1% |  | +66.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +28.5% | +76.1% | +127.2% | +16.4% | +71.5% |  | +64.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +23.8% | +64.9% | +97.6% | +20.0% | +67.2% |  | +54.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +23.8% | +68.1% | +109.4% | +20.0% | +72.0% |  | +58.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +23.8% | +98.9% | +151.8% | +20.0% | +93.7% |  | +77.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +23.8% | +71.1% | +121.3% | +20.0% | +77.3% |  | +62.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +23.8% | +102.4% | +165.4% | +20.0% | +99.4% |  | +82.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +23.8% | +101.5% | +169.7% | +20.0% | +101.8% |  | +83.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +23.8% | +68.1% | +122.9% | +20.0% | +72.7% |  | +61.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +23.8% | +96.7% | +172.7% | +20.0% | +92.3% |  | +81.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +23.8% | +98.8% | +189.9% | +20.0% | +99.7% |  | +86.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +23.8% | +99.3% | +195.1% | +20.0% | +103.3% |  | +88.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +36.5% | +62.0% | +112.5% | +19.9% | +68.9% |  | +60.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +36.5% | +104.2% | +192.5% | +19.9% | +107.1% |  | +92.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +23.8% | +104.2% | +192.5% | +20.0% | +107.1% |  | +89.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +51.0% | +62.0% | +112.5% | +15.6% | +68.9% |  | +62.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +51.0% | +62.0% | +112.5% | +38.9% | +68.9% |  | +66.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +21.5% | +62.0% | +112.5% | +13.3% | +68.9% |  | +55.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +51.0% | +62.0% | +112.5% | +15.6% | +68.9% |  | +62.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +51.0% | +62.0% | +112.5% | +36.8% | +68.9% |  | +66.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +47.0% | +62.0% | +112.5% | +19.7% | +68.9% |  | +62.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +47.0% | +104.2% | +192.5% | +19.7% | +107.1% |  | +94.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +47.0% | +104.2% | +192.5% | +43.8% | +107.1% |  | +98.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +21.7% | +104.2% | +192.5% | +19.4% | +107.1% |  | +89.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +47.0% | +104.2% | +192.5% | +19.7% | +107.1% |  | +94.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +47.0% | +104.2% | +192.5% | +41.7% | +107.1% |  | +98.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +43.4% | +65.2% | +144.1% | +41.4% | +107.1% |  | +80.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +45.8% | +74.9% | +174.9% | +41.7% | +107.1% |  | +88.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +47.0% | +85.0% | +187.2% | +41.7% | +107.1% |  | +93.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +48.1% | +93.1% | +190.2% | +41.7% | +107.1% |  | +96.1% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +26.8% | +59.1% | +115.0% | +18.3% | +83.7% |  | +60.6% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +26.7% | +59.0% | +111.9% | +20.1% | +78.2% |  | +59.2% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +30.6% | +68.8% | +141.9% | +31.6% | +90.2% |  | +72.6% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +54.7% | +98.2% | +191.4% | +36.4% | +121.3% |  | +100.4% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +19.1% | +53.4% | +113.8% | +14.1% | +80.2% |  | +56.1% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +18.8% | +53.2% | +110.8% | +14.3% | +76.6% |  | +54.8% |
| G15.Q75.G67 | month-end | drift | storm | +21.6% | +65.2% | +126.5% | +17.5% | +78.6% |  | +61.9% |
| G15.Q75.G67 | month-end | monthly EW | storm | +21.6% | +65.1% | +122.4% | +18.9% | +74.0% |  | +60.4% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +20.6% | +43.7% | +88.3% | +15.9% | +58.4% |  | +45.4% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +19.7% | +24.7% | +58.9% | +12.9% | +43.8% |  | +32.0% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +19.1% | +47.2% | +102.3% | +23.2% | +63.6% |  | +51.1% |
| G15.Q75.G67 | month-end | monthly EW | none | +18.1% | +72.9% | +155.9% | +30.9% | +85.5% |  | +72.6% |
| Db8x4.Q75x50.Dn30 | daily | drift | storm | +21.6% | +60.3% | +175.1% | +27.6% | +48.4% |  | +66.6% |
| Db8x4.Q75x50.Dn30 | daily | monthly EW | storm | +21.6% | +63.1% | +173.7% | +29.1% | +45.2% |  | +66.5% |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | drift | storm | +15.4% | +59.4% | +187.9% | +28.7% | +36.1% |  | +65.5% |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +15.0% | +62.3% | +184.2% | +29.0% | +35.7% |  | +65.2% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | drift | storm | +17.5% | +56.5% | +177.5% | +29.6% | +47.9% |  | +65.8% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +17.4% | +59.4% | +169.5% | +31.8% | +46.8% |  | +65.0% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +10.1% | +57.0% | +162.7% | +33.6% | +45.8% |  | +61.8% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +15.3% | +40.0% | +129.0% | +27.4% | +32.7% |  | +48.9% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +13.3% | +22.6% | +93.7% | +23.0% | +19.5% |  | +34.4% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +20.3% | +44.8% | +140.6% | +34.4% | +36.2% |  | +55.3% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +26.6% | +69.9% | +196.6% | +45.3% | +54.6% |  | +78.6% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +22.0% | +59.9% | +180.3% | +31.8% | +64.2% |  | +71.7% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +22.1% | +61.9% | +174.0% | +34.6% | +59.6% |  | +70.5% |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +22.3% | +57.6% | +180.7% | +18.0% | +46.0% |  | +64.9% |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +22.4% | +60.4% | +178.1% | +18.0% | +42.7% |  | +64.3% |
| Db8x4.Q75x50.Dn30 | month-end | drift | storm | +16.8% | +67.2% | +176.0% | +33.6% | +71.0% |  | +72.9% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm | +16.7% | +68.5% | +164.4% | +35.7% | +65.6% |  | +70.2% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm + trend half | +16.7% | +45.9% | +119.5% | +31.1% | +49.2% |  | +52.5% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm + trend out | +16.7% | +25.9% | +81.4% | +26.6% | +34.0% |  | +36.9% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | trend half | +16.7% | +50.0% | +132.3% | +38.6% | +53.9% |  | +58.3% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | none | +16.7% | +77.7% | +194.9% | +48.0% | +76.1% |  | +82.7% |
| Db6x3.Q75x50.Dn30 | daily | drift | storm | +20.5% | +60.9% | +163.9% | +27.6% | +36.6% |  | +61.9% |
| Db6x3.Q75x50.Dn30 | daily | monthly EW | storm | +20.6% | +64.9% | +161.3% | +28.5% | +35.4% |  | +62.1% |
| Db6x3.Q75x50.Dn30 | daily, 3-day confirmation | drift | storm | -3.7% | +67.0% | +193.2% | +30.8% | +39.2% |  | +65.3% |
| Db6x3.Q75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | -3.8% | +70.8% | +190.4% | +30.1% | +38.1% |  | +65.1% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | drift | storm | +7.2% | +61.7% | +183.5% | +33.4% | +50.4% |  | +67.3% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +7.2% | +65.3% | +179.2% | +34.9% | +48.6% |  | +67.0% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | -5.8% | +62.7% | +173.2% | +36.8% | +48.1% |  | +63.0% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +4.9% | +43.9% | +132.9% | +31.7% | +34.4% |  | +49.6% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +2.6% | +24.8% | +93.3% | +28.5% | +21.0% |  | +34.0% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +5.7% | +48.8% | +146.7% | +38.9% | +38.0% |  | +55.6% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +7.7% | +76.3% | +212.1% | +49.2% | +56.6% |  | +80.4% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +21.9% | +58.7% | +165.0% | +33.4% | +53.2% |  | +66.4% |
| Db6x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +21.6% | +61.7% | +159.8% | +35.6% | +52.1% |  | +66.1% |
| Db6x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +20.8% | +62.7% | +164.9% | +16.5% | +33.2% |  | +59.6% |
| Db6x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +20.9% | +66.1% | +163.4% | +16.2% | +33.4% |  | +60.0% |
| Db6x3.Q75x50.Dn30 | month-end | drift | storm | +37.3% | +65.7% | +171.5% | +33.1% | +62.3% |  | +74.0% |
| Db6x3.Q75x50.Dn30 | month-end | monthly EW | storm | +37.0% | +68.6% | +159.1% | +34.8% | +58.4% |  | +71.6% |
| Db6x3.Q75x50.Dn30 | month-end | monthly EW | storm + trend half | +38.6% | +45.3% | +117.3% | +31.4% | +43.5% |  | +55.2% |
| Db6x3.Q75x50.Dn30 | month-end | monthly EW | storm + trend out | +40.2% | +24.8% | +81.5% | +28.0% | +29.6% |  | +40.8% |
| Db6x3.Q75x50.Dn30 | month-end | monthly EW | trend half | +38.6% | +49.4% | +129.3% | +39.1% | +47.8% |  | +60.8% |
| Db6x3.Q75x50.Dn30 | month-end | monthly EW | none | +37.0% | +77.7% | +187.3% | +47.3% | +68.0% |  | +83.5% |
| Db7x3.Q75x50.Dn30 | daily | drift | storm | +20.8% | +62.9% | +179.5% | +32.3% | +44.0% |  | +67.9% |
| Db7x3.Q75x50.Dn30 | daily | monthly EW | storm | +20.8% | +66.4% | +176.4% | +33.3% | +41.0% |  | +67.6% |
| Db7x3.Q75x50.Dn30 | daily, 3-day confirmation | drift | storm | +3.4% | +68.7% | +187.0% | +32.0% | +37.2% |  | +65.7% |
| Db7x3.Q75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +3.6% | +71.9% | +184.4% | +31.8% | +36.7% |  | +65.7% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | drift | storm | +7.5% | +61.5% | +172.8% | +33.2% | +47.8% |  | +64.6% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +7.5% | +64.8% | +167.7% | +35.1% | +46.6% |  | +64.3% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | -5.4% | +62.0% | +160.4% | +36.6% | +45.9% |  | +59.9% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +5.2% | +43.8% | +123.4% | +31.2% | +32.5% |  | +47.2% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +2.9% | +25.0% | +85.5% | +27.3% | +19.3% |  | +32.0% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +6.0% | +48.7% | +133.5% | +38.4% | +36.1% |  | +52.5% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +8.0% | +75.7% | +191.6% | +49.0% | +54.4% |  | +75.7% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +22.7% | +60.5% | +182.1% | +35.3% | +60.7% |  | +72.3% |
| Db7x3.Q75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +22.4% | +63.2% | +176.6% | +37.7% | +56.3% |  | +71.3% |
| Db7x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +19.7% | +57.7% | +172.0% | +20.5% | +45.3% |  | +63.0% |
| Db7x3.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +19.7% | +61.1% | +169.6% | +20.0% | +42.7% |  | +62.6% |
| Db7x3.Q75x50.Dn30 | month-end | drift | storm | +38.5% | +68.9% | +179.2% | +35.4% | +70.2% |  | +78.5% |
| Db7x3.Q75x50.Dn30 | month-end | monthly EW | storm | +38.3% | +71.9% | +167.5% | +37.3% | +65.1% |  | +76.0% |
| Db7x3.Q75x50.Dn30 | month-end | monthly EW | storm + trend half | +39.9% | +48.6% | +118.4% | +33.3% | +49.1% |  | +57.8% |
| Db7x3.Q75x50.Dn30 | month-end | monthly EW | storm + trend out | +41.5% | +27.9% | +77.4% | +29.2% | +34.2% |  | +42.0% |
| Db7x3.Q75x50.Dn30 | month-end | monthly EW | trend half | +39.9% | +52.7% | +132.0% | +41.0% | +53.8% |  | +63.9% |
| Db7x3.Q75x50.Dn30 | month-end | monthly EW | none | +38.3% | +81.2% | +200.7% | +50.0% | +75.6% |  | +89.2% |
| Db8x4.Q75x50.Dn25 | daily | drift | storm | +21.6% | +63.0% | +184.4% | +29.8% | +51.4% |  | +70.0% |
| Db8x4.Q75x50.Dn25 | daily | monthly EW | storm | +21.6% | +66.3% | +181.8% | +31.3% | +48.0% |  | +69.8% |
| Db8x4.Q75x50.Dn25 | daily, 3-day confirmation | drift | storm | +15.4% | +64.0% | +181.8% | +30.7% | +36.3% |  | +65.6% |
| Db8x4.Q75x50.Dn25 | daily, 3-day confirmation | monthly EW | storm | +15.0% | +67.1% | +178.6% | +31.2% | +35.2% |  | +65.4% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | drift | storm | +17.5% | +56.9% | +168.3% | +31.5% | +50.7% |  | +65.0% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | monthly EW | storm | +17.4% | +60.1% | +161.0% | +34.0% | +49.1% |  | +64.3% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +10.1% | +57.1% | +154.0% | +34.9% | +47.4% |  | +60.7% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | monthly EW | storm + trend half | +15.3% | +39.8% | +121.2% | +29.5% | +35.3% |  | +48.2% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | monthly EW | storm + trend out | +13.3% | +21.5% | +86.6% | +25.0% | +22.2% |  | +33.7% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | monthly EW | trend half | +20.3% | +44.5% | +132.5% | +35.6% | +38.9% |  | +54.4% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation | monthly EW | none | +26.6% | +70.7% | +187.3% | +45.8% | +57.0% |  | +77.5% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation, list join | drift | storm | +22.0% | +59.9% | +189.3% | +34.6% | +68.7% |  | +74.9% |
| Db8x4.Q75x50.Dn25 | daily, 5-day confirmation, list join | monthly EW | storm | +22.1% | +62.2% | +180.7% | +37.6% | +64.0% |  | +73.3% |
| Db8x4.Q75x50.Dn25 | daily, Breakout/Pullback/Ignition events only | drift | storm | +22.1% | +61.1% | +181.7% | +19.0% | +32.1% |  | +63.2% |
| Db8x4.Q75x50.Dn25 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +22.2% | +64.2% | +179.5% | +18.9% | +31.8% |  | +63.3% |
| Db8x4.Q75x50.Dn25 | month-end | drift | storm | +16.8% | +67.6% | +180.5% | +34.0% | +71.3% |  | +74.0% |
| Db8x4.Q75x50.Dn25 | month-end | monthly EW | storm | +16.7% | +69.6% | +166.2% | +35.9% | +65.2% |  | +70.7% |
| Db8x4.Q75x50.Dn25 | month-end | monthly EW | storm + trend half | +16.7% | +46.7% | +120.4% | +32.3% | +50.3% |  | +53.3% |
| Db8x4.Q75x50.Dn25 | month-end | monthly EW | storm + trend out | +16.7% | +26.3% | +81.6% | +28.7% | +36.3% |  | +37.9% |
| Db8x4.Q75x50.Dn25 | month-end | monthly EW | trend half | +16.7% | +50.8% | +133.2% | +39.6% | +54.7% |  | +59.0% |
| Db8x4.Q75x50.Dn25 | month-end | monthly EW | none | +16.7% | +78.8% | +196.9% | +47.0% | +75.1% |  | +82.9% |
| Db8x4.Q75x50.Dn22 | daily | drift | storm | +21.6% | +59.0% | +182.3% | +25.1% | +40.0% |  | +65.6% |
| Db8x4.Q75x50.Dn22 | daily | monthly EW | storm | +21.6% | +62.0% | +179.0% | +26.7% | +39.3% |  | +65.7% |
| Db8x4.Q75x50.Dn22 | daily, 3-day confirmation | drift | storm | +15.2% | +55.4% | +189.0% | +30.5% | +43.3% |  | +66.7% |
| Db8x4.Q75x50.Dn22 | daily, 3-day confirmation | monthly EW | storm | +14.8% | +58.6% | +185.8% | +30.7% | +42.2% |  | +66.4% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | drift | storm | +15.8% | +50.7% | +175.7% | +32.9% | +56.3% |  | +66.3% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | monthly EW | storm | +15.6% | +54.3% | +168.5% | +35.0% | +54.5% |  | +65.6% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +15.7% | +51.4% | +161.1% | +36.1% | +54.6% |  | +63.8% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | monthly EW | storm + trend half | +13.5% | +34.4% | +126.9% | +30.4% | +40.7% |  | +49.2% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | monthly EW | storm + trend out | +11.5% | +16.6% | +90.8% | +26.0% | +27.7% |  | +34.5% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | monthly EW | trend half | +12.1% | +39.0% | +138.4% | +37.6% | +44.3% |  | +54.3% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation | monthly EW | none | +12.5% | +64.6% | +195.5% | +49.1% | +62.3% |  | +76.8% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation, list join | drift | storm | +20.3% | +60.3% | +178.8% | +31.9% | +55.9% |  | +69.4% |
| Db8x4.Q75x50.Dn22 | daily, 5-day confirmation, list join | monthly EW | storm | +20.2% | +62.2% | +172.0% | +35.0% | +55.3% |  | +68.9% |
| Db8x4.Q75x50.Dn22 | daily, Breakout/Pullback/Ignition events only | drift | storm | +22.1% | +55.0% | +178.1% | +14.6% | +31.0% |  | +60.2% |
| Db8x4.Q75x50.Dn22 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +22.2% | +58.0% | +175.8% | +14.6% | +30.1% |  | +60.1% |
| Db8x4.Q75x50.Dn22 | month-end | drift | storm | +16.8% | +70.4% | +173.1% | +29.3% | +59.0% |  | +69.7% |
| Db8x4.Q75x50.Dn22 | month-end | monthly EW | storm | +16.7% | +72.5% | +161.0% | +31.0% | +55.1% |  | +67.2% |
| Db8x4.Q75x50.Dn22 | month-end | monthly EW | storm + trend half | +16.7% | +48.6% | +115.0% | +28.0% | +41.1% |  | +49.9% |
| Db8x4.Q75x50.Dn22 | month-end | monthly EW | storm + trend out | +16.7% | +27.6% | +76.2% | +25.0% | +28.0% |  | +34.7% |
| Db8x4.Q75x50.Dn22 | month-end | monthly EW | trend half | +16.7% | +52.9% | +127.0% | +35.1% | +45.3% |  | +55.4% |
| Db8x4.Q75x50.Dn22 | month-end | monthly EW | none | +16.7% | +82.3% | +189.9% | +41.8% | +64.4% |  | +79.0% |
| Db8x2.Q75x50.Dn30 | daily | drift | storm | +19.0% | +59.0% | +157.4% | +30.2% | +53.6% |  | +63.8% |
| Db8x2.Q75x50.Dn30 | daily | monthly EW | storm | +19.2% | +62.2% | +155.4% | +31.3% | +51.6% |  | +64.0% |
| Db8x2.Q75x50.Dn30 | daily, 3-day confirmation | drift | storm | +13.7% | +63.7% | +186.2% | +32.8% | +37.1% |  | +66.7% |
| Db8x2.Q75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +13.6% | +66.7% | +182.7% | +32.7% | +36.7% |  | +66.5% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | drift | storm | +16.5% | +59.0% | +174.3% | +33.5% | +49.3% |  | +66.5% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +16.3% | +62.2% | +167.9% | +35.6% | +48.7% |  | +66.1% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +1.1% | +60.0% | +161.5% | +37.6% | +48.6% |  | +61.8% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +13.8% | +42.5% | +127.6% | +31.7% | +35.3% |  | +50.2% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +11.3% | +24.7% | +92.5% | +27.8% | +22.6% |  | +35.8% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +14.6% | +47.4% | +139.2% | +38.9% | +38.9% |  | +55.8% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +16.8% | +72.9% | +194.9% | +49.5% | +56.6% |  | +78.1% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +19.9% | +58.1% | +158.1% | +34.5% | +68.9% |  | +67.9% |
| Db8x2.Q75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +19.8% | +60.8% | +151.9% | +37.1% | +64.9% |  | +66.9% |
| Db8x2.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +17.0% | +56.8% | +165.8% | +20.6% | +49.1% |  | +61.9% |
| Db8x2.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +17.3% | +60.0% | +163.4% | +20.2% | +45.2% |  | +61.2% |
| Db8x2.Q75x50.Dn30 | month-end | drift | storm | +15.1% | +65.0% | +156.3% | +33.5% | +74.4% |  | +68.9% |
| Db8x2.Q75x50.Dn30 | month-end | monthly EW | storm | +15.0% | +67.4% | +143.6% | +35.6% | +69.7% |  | +66.3% |
| Db8x2.Q75x50.Dn30 | month-end | monthly EW | storm + trend half | +15.0% | +44.9% | +108.4% | +31.2% | +53.3% |  | +50.6% |
| Db8x2.Q75x50.Dn30 | month-end | monthly EW | storm + trend out | +15.0% | +24.9% | +77.5% | +26.8% | +38.1% |  | +36.5% |
| Db8x2.Q75x50.Dn30 | month-end | monthly EW | trend half | +15.0% | +48.9% | +121.4% | +38.9% | +58.2% |  | +56.5% |
| Db8x2.Q75x50.Dn30 | month-end | monthly EW | none | +15.0% | +76.5% | +173.9% | +48.1% | +80.5% |  | +78.8% |
| Db8x4.Q100x50.U75x100.Dn30 | daily | drift | storm | +27.8% | +58.0% | +182.4% | +33.6% | +52.7% |  | +70.9% |
| Db8x4.Q100x50.U75x100.Dn30 | daily | monthly EW | storm | +27.9% | +59.7% | +177.3% | +33.4% | +49.5% |  | +69.6% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | drift | storm | +20.5% | +45.3% | +167.0% | +37.4% | +38.7% |  | +61.8% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | monthly EW | storm | +20.2% | +47.2% | +163.1% | +35.8% | +38.2% |  | +60.9% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | drift | storm | +20.9% | +47.4% | +165.7% | +42.5% | +49.7% |  | +65.2% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm | +20.6% | +50.1% | +163.9% | +44.2% | +48.5% |  | +65.5% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +20.7% | +49.3% | +155.4% | +45.9% | +48.9% |  | +64.0% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +19.0% | +32.2% | +124.6% | +38.7% | +34.8% |  | +49.9% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +17.3% | +16.0% | +90.2% | +33.3% | +21.9% |  | +35.7% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +17.5% | +36.6% | +137.5% | +43.1% | +38.2% |  | +54.5% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | none | +17.4% | +59.6% | +193.6% | +55.7% | +55.9% |  | +76.4% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | drift | storm | +25.9% | +60.3% | +169.7% | +42.3% | +66.6% |  | +72.9% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +25.8% | +61.6% | +164.9% | +44.6% | +61.9% |  | +71.7% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +22.3% | +56.9% | +184.7% | +21.5% | +47.7% |  | +66.6% |
| Db8x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +22.4% | +58.1% | +179.2% | +21.6% | +44.3% |  | +65.1% |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | drift | storm | +16.8% | +64.5% | +169.5% | +42.2% | +70.3% |  | +72.7% |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm | +16.7% | +65.2% | +161.2% | +43.5% | +64.6% |  | +70.2% |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm + trend half | +16.7% | +44.4% | +114.0% | +37.7% | +48.8% |  | +52.3% |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm + trend out | +16.7% | +25.8% | +74.5% | +32.1% | +34.1% |  | +36.6% |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | trend half | +16.7% | +48.4% | +129.8% | +44.7% | +53.5% |  | +58.6% |
| Db8x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | none | +16.7% | +74.0% | +199.9% | +54.4% | +75.1% |  | +84.0% |
| Db9x4.Q100x50.U75x100.Dn30 | daily | drift | storm | +20.8% | +55.7% | +149.8% | +34.8% | +55.6% |  | +63.3% |
| Db9x4.Q100x50.U75x100.Dn30 | daily | monthly EW | storm | +20.8% | +57.7% | +146.2% | +34.7% | +52.8% |  | +62.4% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | drift | storm | +20.8% | +42.8% | +156.6% | +36.3% | +41.9% |  | +59.7% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 3-day confirmation | monthly EW | storm | +20.4% | +44.7% | +153.1% | +34.8% | +41.5% |  | +58.9% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | drift | storm | +21.0% | +42.5% | +155.9% | +40.6% | +53.5% |  | +62.7% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm | +20.8% | +45.1% | +154.3% | +42.1% | +52.4% |  | +63.0% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +20.9% | +44.1% | +146.2% | +44.2% | +52.7% |  | +61.6% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +19.1% | +27.3% | +118.2% | +36.0% | +38.4% |  | +47.8% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +17.4% | +11.2% | +86.3% | +30.1% | +25.1% |  | +34.0% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +17.6% | +31.5% | +130.7% | +40.3% | +41.8% |  | +52.4% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation | monthly EW | none | +17.5% | +54.3% | +182.9% | +53.5% | +60.0% |  | +73.6% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | drift | storm | +25.8% | +53.7% | +139.9% | +41.1% | +69.9% |  | +66.1% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +25.7% | +54.8% | +134.7% | +43.1% | +65.3% |  | +64.7% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +20.2% | +56.1% | +155.2% | +21.2% | +52.5% |  | +61.0% |
| Db9x4.Q100x50.U75x100.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +21.8% | +57.1% | +151.6% | +21.4% | +48.6% |  | +60.1% |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | drift | storm | +16.8% | +60.0% | +139.0% | +43.4% | +71.5% |  | +66.1% |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm | +16.7% | +61.3% | +130.0% | +44.4% | +65.9% |  | +63.7% |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm + trend half | +16.7% | +40.9% | +98.3% | +38.3% | +50.0% |  | +48.8% |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | storm + trend out | +16.7% | +22.6% | +70.2% | +32.4% | +35.2% |  | +35.4% |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | trend half | +16.7% | +44.8% | +112.1% | +45.3% | +54.8% |  | +54.7% |
| Db9x4.Q100x50.U75x100.Dn30 | month-end | monthly EW | none | +16.7% | +69.9% | +162.0% | +55.3% | +76.5% |  | +76.1% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -4.4% | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm [executed one close later] | -7.2% | -28.5% | -20.1% | -23.5% | -24.8% | -19.9% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -4.4% | -29.2% | -20.8% | -20.5% | -21.0% | -19.5% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -4.4% | -29.2% | -21.0% | -20.2% | -20.9% | -19.5% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -4.4% | -25.1% | -21.3% | -20.8% | -22.9% | -23.6% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -4.4% | -25.9% | -21.0% | -22.2% | -23.1% | -25.9% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -4.4% | -28.0% | -21.0% | -23.9% | -23.4% | -25.5% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -4.4% | -29.5% | -21.0% | -23.4% | -23.3% | -21.2% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -4.4% | -28.5% | -20.9% | -23.0% | -23.3% | -21.2% |
| G15.Q75.G67 | storm + trend half | -2.2% | -28.1% | -16.2% | -22.0% | -19.1% | -18.5% |
| G15.Q75.G67 | storm + trend out | 0.0% | -28.5% | -11.5% | -22.0% | -15.2% | -16.6% |
| G15.Q75.G67 | trend half | -28.6% | -30.0% | -22.8% | -30.5% | -19.9% | -18.5% |
| G15.Q75.G67 | none | -50.0% | -32.2% | -33.2% | -35.3% | -24.4% | -20.7% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -4.4% | -21.6% | -13.0% | -20.8% | -15.6% | -14.4% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -4.4% | -23.3% | -15.5% | -22.0% | -17.9% | -18.3% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -11.1% | -21.6% | -13.0% | -26.2% | -15.6% | -14.4% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -4.4% | -25.4% | -18.3% | -18.8% | -17.9% | -13.2% |
| G15.Q75.G67 | storm, V-shape 2x all | -4.4% | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -4.4% | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -4.4% | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm + V 1x all | -4.4% | -28.4% | -20.2% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm + V 2x top-quartile | -4.4% | -28.4% | -20.2% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm + V 2x all | -4.4% | -28.4% | -20.6% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm + V 3x top-quartile | -4.4% | -28.4% | -20.2% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -4.4% | -28.4% | -20.6% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm + V stop-sized all | -4.4% | -28.4% | -20.6% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -4.4% | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm + V 2x all, index exit | -4.4% | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -4.4% | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -4.4% | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -4.4% | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -4.4% | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm, 2x in V windows | -4.4% | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -4.4% | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -4.4% | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -4.4% | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -4.4% | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -4.4% | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -4.4% | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -4.4% | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -4.4% | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -4.4% | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -4.4% | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -4.4% | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | -4.4% | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | -4.4% | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | -4.4% | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | -4.4% | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| Db8x4.Q75x50.Dn30 | storm | -4.4% | -25.9% | -23.4% | -26.1% | -23.7% | -24.9% |
| Db8x4.Q75x50.Dn30 | storm [executed one close later] | -7.2% | -27.7% | -21.6% | -27.5% | -25.4% | -24.0% |
| Db8x4.Q75x50.Dn30 | storm + trend half | -2.2% | -27.9% | -19.0% | -26.1% | -20.1% | -22.8% |
| Db8x4.Q75x50.Dn30 | storm + trend out | 0.0% | -30.6% | -14.5% | -26.1% | -16.5% | -20.9% |
| Db8x4.Q75x50.Dn30 | trend half | -30.3% | -29.1% | -24.4% | -30.6% | -20.9% | -22.8% |
| Db8x4.Q75x50.Dn30 | none | -52.3% | -28.4% | -33.9% | -33.8% | -25.1% | -24.9% |
| Db6x3.Q75x50.Dn30 | storm | -4.4% | -26.2% | -23.1% | -26.1% | -23.0% | -24.9% |
| Db6x3.Q75x50.Dn30 | storm [executed one close later] | -7.2% | -27.8% | -21.5% | -27.5% | -24.8% | -24.0% |
| Db6x3.Q75x50.Dn30 | storm + trend half | -2.2% | -28.0% | -18.7% | -26.1% | -19.4% | -22.8% |
| Db6x3.Q75x50.Dn30 | storm + trend out | 0.0% | -30.5% | -14.2% | -26.1% | -15.8% | -20.9% |
| Db6x3.Q75x50.Dn30 | trend half | -29.4% | -29.2% | -26.1% | -30.6% | -20.1% | -22.8% |
| Db6x3.Q75x50.Dn30 | none | -51.0% | -28.8% | -37.1% | -33.8% | -24.5% | -24.9% |
| Db7x3.Q75x50.Dn30 | storm | -4.4% | -26.2% | -23.2% | -26.1% | -23.2% | -24.9% |
| Db7x3.Q75x50.Dn30 | storm [executed one close later] | -7.2% | -27.8% | -21.6% | -27.5% | -25.0% | -24.0% |
| Db7x3.Q75x50.Dn30 | storm + trend half | -2.2% | -28.0% | -18.9% | -26.1% | -19.6% | -22.8% |
| Db7x3.Q75x50.Dn30 | storm + trend out | 0.0% | -30.5% | -14.7% | -26.1% | -16.0% | -20.9% |
| Db7x3.Q75x50.Dn30 | trend half | -29.4% | -29.2% | -24.4% | -30.6% | -20.3% | -22.8% |
| Db7x3.Q75x50.Dn30 | none | -51.0% | -28.8% | -33.7% | -33.8% | -24.7% | -24.9% |
| Db8x4.Q75x50.Dn25 | storm | -4.4% | -26.0% | -23.3% | -25.7% | -23.6% | -22.1% |
| Db8x4.Q75x50.Dn25 | storm [executed one close later] | -7.2% | -27.7% | -21.5% | -27.0% | -25.5% | -20.7% |
| Db8x4.Q75x50.Dn25 | storm + trend half | -2.2% | -28.0% | -19.0% | -25.7% | -20.0% | -19.6% |
| Db8x4.Q75x50.Dn25 | storm + trend out | 0.0% | -30.7% | -14.7% | -25.7% | -16.4% | -18.2% |
| Db8x4.Q75x50.Dn25 | trend half | -31.6% | -29.2% | -24.4% | -30.2% | -20.9% | -19.6% |
| Db8x4.Q75x50.Dn25 | none | -54.1% | -28.5% | -33.6% | -33.4% | -25.3% | -22.1% |
| Db8x4.Q75x50.Dn22 | storm | -4.4% | -25.2% | -23.3% | -26.7% | -23.2% | -22.9% |
| Db8x4.Q75x50.Dn22 | storm [executed one close later] | -7.2% | -27.3% | -21.5% | -28.1% | -24.8% | -21.4% |
| Db8x4.Q75x50.Dn22 | storm + trend half | -2.2% | -27.8% | -19.0% | -26.7% | -19.2% | -20.4% |
| Db8x4.Q75x50.Dn22 | storm + trend out | 0.0% | -31.1% | -14.7% | -26.7% | -15.1% | -19.2% |
| Db8x4.Q75x50.Dn22 | trend half | -33.1% | -29.1% | -24.4% | -31.2% | -20.1% | -20.4% |
| Db8x4.Q75x50.Dn22 | none | -56.1% | -27.8% | -33.6% | -34.3% | -25.0% | -22.9% |
| Db8x2.Q75x50.Dn30 | storm | -4.4% | -25.9% | -23.2% | -26.3% | -23.7% | -25.8% |
| Db8x2.Q75x50.Dn30 | storm [executed one close later] | -7.2% | -27.7% | -21.6% | -27.5% | -25.4% | -24.8% |
| Db8x2.Q75x50.Dn30 | storm + trend half | -2.2% | -27.9% | -18.9% | -26.3% | -20.1% | -23.6% |
| Db8x2.Q75x50.Dn30 | storm + trend out | 0.0% | -30.6% | -14.7% | -26.3% | -16.5% | -21.8% |
| Db8x2.Q75x50.Dn30 | trend half | -29.4% | -29.1% | -24.4% | -30.8% | -20.9% | -23.6% |
| Db8x2.Q75x50.Dn30 | none | -51.0% | -28.4% | -33.7% | -34.0% | -25.1% | -25.8% |
| Db8x4.Q100x50.U75x100.Dn30 | storm | -4.4% | -24.2% | -21.5% | -23.0% | -23.0% | -23.7% |
| Db8x4.Q100x50.U75x100.Dn30 | storm [executed one close later] | -7.2% | -25.5% | -19.5% | -23.0% | -24.9% | -22.3% |
| Db8x4.Q100x50.U75x100.Dn30 | storm + trend half | -2.2% | -27.3% | -18.1% | -23.0% | -19.3% | -21.3% |
| Db8x4.Q100x50.U75x100.Dn30 | storm + trend out | 0.0% | -31.1% | -14.7% | -23.0% | -15.5% | -19.4% |
| Db8x4.Q100x50.U75x100.Dn30 | trend half | -40.4% | -28.6% | -24.4% | -30.8% | -20.2% | -21.3% |
| Db8x4.Q100x50.U75x100.Dn30 | none | -65.7% | -26.9% | -33.6% | -36.4% | -24.8% | -23.7% |
| Db9x4.Q100x50.U75x100.Dn30 | storm | -4.4% | -24.2% | -23.4% | -23.0% | -22.5% | -23.7% |
| Db9x4.Q100x50.U75x100.Dn30 | storm [executed one close later] | -7.2% | -25.5% | -21.8% | -23.0% | -24.7% | -22.3% |
| Db9x4.Q100x50.U75x100.Dn30 | storm + trend half | -2.2% | -27.3% | -19.5% | -23.0% | -19.0% | -21.3% |
| Db9x4.Q100x50.U75x100.Dn30 | storm + trend out | 0.0% | -31.1% | -15.7% | -23.0% | -15.6% | -19.4% |
| Db9x4.Q100x50.U75x100.Dn30 | trend half | -40.4% | -28.6% | -25.7% | -30.7% | -20.0% | -21.3% |
| Db9x4.Q100x50.U75x100.Dn30 | none | -65.7% | -26.9% | -35.1% | -36.4% | -24.3% | -23.7% |
| exposure: storm (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.11 | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.52 | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.13 | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.16 | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -48.8% | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +45.0% | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.9% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 75; median capture 25%, median share of time held 31%, median round trips 5, median re-buy price vs the previous exit +30.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 3 | 17% | +14479% | +246% | 25% | -76% | +1% | +118% | +2926% |
| CSU.TO | 2009-05-08 → 2025-07-23 | 16.2 | 9 | 56% | +14338% | +1525% | 56% | -30% | +1% | +227% | +18% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| TDG | 2008-01-03 → 2024-11-27 | 16.9 | 5 | 23% | +6968% | +83% | 14% | -63% | -10% | +127% | +164% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 5 | 27% | +6125% | +56% | 11% | -48% | -16% | +67% | +35% |
| 6857.T | 2012-06-29 → 2026-11-18 | 14.4 | 4 | 14% | +5241% | +107% | 18% | -59% | -16% | +82% | +159% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 5 | 15% | +5064% | +74% | 14% | -38% | -11% | +38% | +194% |
| MELI | 2010-04-19 → 2025-08-14 | 15.3 | 16 | 37% | +4761% | -1% | -0% | -69% | -28% | +37% | +23% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 13 | 46% | +4031% | +310% | 38% | -53% | -11% | +82% | +20% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 11 | 31% | +3999% | -3% | -1% | -59% | -27% | +45% | +17% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 6 | 35% | +3634% | +145% | 25% | -66% | -15% | +120% | +53% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 11 | 33% | +3268% | +57% | 13% | -64% | -17% | +97% | +28% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 4 | 49% | +2985% | +523% | 53% | -46% | -9% | +240% | +27% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 12 | 29% | +2740% | -27% | -10% | -54% | -18% | +42% | +15% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 8 | 19% | +2436% | -9% | -3% | -66% | -22% | +45% | +22% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 4 | 17% | +2385% | -35% | -13% | -65% | -21% | +5% | +358% |
| NFLX | 2011-01-05 → 2022-01-05 | 11.0 | 7 | 34% | +2110% | +134% | 27% | -82% | -19% | +136% | +35% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| DPLM.L | 2010-11-18 → 2026-11-19 | 16.0 | 17 | 46% | +1904% | +14% | 4% | -48% | -19% | +25% | +15% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 48% | +1826% | +69% | 18% | -51% | -19% | +83% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 7% | +1825% | -11% | -4% | -61% | -5% | -0% | +54% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 46% | +1819% | +88% | 21% | -77% | -20% | +71% | +22% |
| SIKA.SW | 2009-07-31 → 2024-07-05 | 14.9 | 4 | 25% | +1734% | +204% | 38% | -52% | -7% | +95% | +16% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| 005935.KS | 2010-10-07 → 2026-11-11 | 16.1 | 3 | 10% | +1665% | -5% | -2% | -57% | -12% | +4% | +498% |
| 068270.KS | 2009-08-03 → 2026-12-31 | 17.4 | 6 | 6% | +1624% | +8% | 3% | -71% | -12% | +11% | +26% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 57% | +1578% | +245% | 44% | -51% | -14% | +112% | +12% |
| SHOP.TO | 2017-08-25 → 2026-12-31 | 9.3 | 9 | 32% | +1550% | +3% | 1% | -85% | -23% | +22% | +21% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 83; median capture 28%, median share of time held 36%, median round trips 7, median re-buy price vs the previous exit +21.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 4 | 19% | +14479% | +274% | 26% | -76% | +1% | +118% | +50% |
| CSU.TO | 2009-05-08 → 2025-07-23 | 16.2 | 13 | 74% | +14338% | +2410% | 65% | -30% | -19% | +227% | +14% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| TDG | 2008-01-03 → 2025-08-21 | 17.6 | 9 | 36% | +7782% | +102% | 16% | -63% | -13% | +127% | +30% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 5 | 27% | +6125% | +56% | 11% | -48% | -16% | +67% | +35% |
| 6857.T | 2012-06-29 → 2026-11-18 | 14.4 | 4 | 14% | +5241% | +107% | 18% | -59% | -16% | +82% | +159% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 11 | 35% | +5064% | +199% | 28% | -38% | -11% | +43% | +15% |
| MELI | 2010-04-19 → 2025-08-14 | 15.3 | 19 | 43% | +4761% | -2% | -0% | -69% | -28% | +37% | +17% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 16 | 54% | +4031% | +367% | 41% | -53% | -11% | +82% | +18% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 13 | 35% | +3999% | -9% | -3% | -59% | -27% | +45% | +16% |
| BKNG | 2008-05-30 → 2025-10-02 | 17.3 | 15 | 41% | +3990% | +159% | 26% | -66% | -22% | +67% | +19% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 7 | 42% | +3634% | +194% | 30% | -66% | -15% | +120% | +30% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 11 | 33% | +3268% | +57% | 13% | -64% | -17% | +97% | +28% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 5 | 57% | +2985% | +723% | 61% | -46% | -9% | +240% | +24% |
| PANW | 2014-02-07 → 2026-11-12 | 12.8 | 12 | 47% | +2844% | +98% | 20% | -48% | -23% | +105% | +25% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 14 | 35% | +2740% | -19% | -6% | -54% | -18% | +42% | +15% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 6 | 31% | +2385% | -7% | -2% | -65% | -16% | +19% | +68% |
| MPWR | 2015-11-03 → 2026-07-22 | 10.7 | 9 | 63% | +2341% | +432% | 52% | -52% | -19% | +122% | +21% |
| NFLX | 2011-01-05 → 2022-01-05 | 11.0 | 7 | 34% | +2110% | +134% | 27% | -82% | -19% | +136% | +35% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| HEI | 2012-12-12 → 2026-12-31 | 14.1 | 10 | 46% | +1952% | +294% | 45% | -58% | -14% | +147% | +15% |
| DPLM.L | 2010-11-18 → 2026-11-19 | 16.0 | 18 | 53% | +1904% | +30% | 9% | -48% | -19% | +25% | +16% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 48% | +1826% | +69% | 18% | -51% | -19% | +83% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 7% | +1825% | -11% | -4% | -61% | -5% | -0% | +54% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 46% | +1819% | +88% | 21% | -77% | -20% | +71% | +22% |
| KLAC | 2017-12-22 → 2026-07-30 | 8.6 | 11 | 58% | +1771% | +154% | 32% | -44% | -15% | +109% | +18% |
| SIKA.SW | 2009-07-31 → 2024-10-21 | 15.2 | 7 | 27% | +1758% | +120% | 27% | -52% | -13% | +95% | +15% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 92; median capture 37%, median share of time held 46%, median round trips 4, median re-buy price vs the previous exit +72.5% (100% of re-entries above the exit price), median worst stock drawdown in the span -55% vs median worst trade -12%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 4 | 43% | +14479% | +3250% | 70% | -76% | +1% | +770% | +15% |
| CSU.TO | 2009-05-08 → 2025-10-31 | 16.5 | 5 | 83% | +10608% | +4684% | 83% | -34% | +1% | +2176% | +24% |
| 042700.KS | 2014-04-01 → 2026-06-11 | 12.2 | 3 | 24% | +9748% | +246% | 27% | -70% | -30% | +166% | +610% |
| TDG | 2008-01-03 → 2025-11-28 | 17.9 | 6 | 51% | +8125% | +414% | 37% | -63% | -11% | +157% | +75% |
| AVGO | 2014-10-20 → 2026-12-31 | 12.2 | 2 | 46% | +6530% | +619% | 47% | -48% | +129% | +214% | +822% |
| NFLX | 2010-02-03 → 2022-01-05 | 11.9 | 4 | 76% | +6313% | +997% | 58% | -82% | -11% | +638% | +26% |
| 2382.HK | 2012-03-02 → 2022-03-31 | 10.1 | 3 | 78% | +5239% | +1516% | 70% | -64% | -44% | +773% | +90% |
| 6857.T | 2012-06-29 → 2026-12-31 | 14.5 | 3 | 29% | +5138% | +313% | 36% | -59% | -16% | +174% | +275% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 5 | 43% | +5064% | +403% | 41% | -38% | +27% | +53% | +81% |
| REGN | 2009-07-29 → 2024-10-09 | 15.2 | 9 | 43% | +4630% | +167% | 25% | -54% | -18% | +354% | +30% |
| MELI | 2010-04-19 → 2025-11-28 | 15.6 | 11 | 71% | +4241% | +535% | 49% | -69% | -13% | +325% | +19% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 64% | +4069% | +1113% | 67% | -52% | -27% | +574% | +100% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 7 | 60% | +4031% | +1253% | 70% | -53% | -7% | +771% | +15% |
| AXON | 2013-08-20 → 2026-05-29 | 12.8 | 7 | 61% | +4028% | +77% | 15% | -60% | -44% | +114% | +70% |
| BKNG | 2008-05-30 → 2025-12-31 | 17.6 | 4 | 46% | +3946% | +831% | 60% | -66% | -22% | +755% | +22% |
| NVDA | 2017-05-16 → 2026-12-31 | 9.6 | 3 | 73% | +3894% | +305% | 38% | -66% | -2% | +210% | +214% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 5 | 66% | +3268% | +876% | 65% | -64% | -17% | +365% | +22% |
| SMCI | 2012-01-19 → 2025-10-29 | 13.8 | 4 | 37% | +3046% | +366% | 45% | -85% | -5% | +158% | +42% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 2 | 19% | +2893% | +139% | 26% | -54% | +22% | +96% | +1154% |
| NVMI.TA | 2016-05-11 → 2026-12-31 | 10.6 | 3 | 68% | +2405% | +126% | 25% | -54% | -9% | +139% | +234% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 3 | 28% | +2385% | -11% | -4% | -65% | -16% | +5% | +429% |
| CPRT | 2009-08-18 → 2025-03-05 | 15.5 | 3 | 39% | +2380% | +386% | 49% | -44% | -5% | +334% | +158% |
| BEAN.SW | 2010-06-03 → 2026-10-30 | 16.4 | 4 | 30% | +2314% | +121% | 25% | -48% | -11% | +66% | +118% |
| RMS.PA | 2009-09-14 → 2025-07-23 | 15.9 | 15 | 64% | +2134% | +149% | 29% | -46% | -13% | +43% | +16% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 2 | 63% | +1997% | +621% | 65% | -53% | -9% | +694% | +191% |
| DPLM.L | 2010-11-18 → 2026-12-31 | 16.1 | 14 | 53% | +1991% | +91% | 21% | -48% | -22% | +131% | +16% |
| ODFL | 2012-05-25 → 2023-12-12 | 11.5 | 3 | 56% | +1906% | +539% | 62% | -38% | +23% | +140% | +103% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 9 | 59% | +1819% | +208% | 38% | -77% | -15% | +153% | +20% |
| ADDT-B.ST | 2011-04-27 → 2025-11-07 | 14.5 | 7 | 28% | +1816% | -53% | -25% | -54% | -32% | +6% | +127% |
| URI | 2012-12-24 → 2025-11-14 | 12.9 | 3 | 46% | +1815% | +164% | 33% | -64% | -10% | +120% | +170% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 86; median capture 35%, median share of time held 43%, median round trips 4, median re-buy price vs the previous exit +48.2% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -11%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 3 | 25% | +14479% | +380% | 31% | -76% | +1% | +203% | +1437% |
| CSU.TO | 2009-05-08 → 2025-10-31 | 16.5 | 5 | 83% | +10608% | +4684% | 83% | -34% | +1% | +2176% | +24% |
| TDG | 2008-01-03 → 2025-11-28 | 17.9 | 5 | 29% | +8125% | +82% | 14% | -63% | -10% | +157% | +166% |
| AVGO | 2014-10-20 → 2026-12-31 | 12.2 | 2 | 42% | +6530% | +380% | 37% | -48% | +53% | +214% | +1282% |
| NFLX | 2010-02-03 → 2022-01-05 | 11.9 | 4 | 76% | +6313% | +997% | 58% | -82% | -11% | +638% | +26% |
| 2382.HK | 2012-03-02 → 2022-03-31 | 10.1 | 3 | 78% | +5239% | +1516% | 70% | -64% | -44% | +773% | +90% |
| 6857.T | 2012-06-29 → 2026-12-31 | 14.5 | 3 | 16% | +5138% | +127% | 21% | -59% | -16% | +81% | +476% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 5 | 35% | +5064% | +216% | 29% | -38% | -11% | +53% | +91% |
| MELI | 2010-04-19 → 2025-11-28 | 15.6 | 11 | 71% | +4241% | +535% | 49% | -69% | -13% | +325% | +19% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 63% | +4069% | +937% | 63% | -52% | -27% | +406% | +25% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 7 | 60% | +4031% | +1253% | 70% | -53% | -7% | +771% | +15% |
| BKNG | 2008-05-30 → 2025-04-09 | 16.9 | 4 | 43% | +3369% | +699% | 59% | -66% | -22% | +755% | +22% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 5 | 66% | +3268% | +876% | 65% | -64% | -17% | +365% | +22% |
| SMCI | 2012-01-19 → 2025-10-29 | 13.8 | 4 | 37% | +3046% | +366% | 45% | -85% | -5% | +158% | +42% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 2 | 19% | +2893% | +139% | 26% | -54% | +22% | +96% | +1154% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 8 | 40% | +2740% | +42% | 10% | -54% | -18% | +170% | +20% |
| NVDA | 2017-12-27 → 2026-12-31 | 9.0 | 3 | 67% | +2664% | +174% | 30% | -66% | -8% | +179% | +220% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 3 | 28% | +2385% | -11% | -4% | -65% | -16% | +5% | +429% |
| AXON | 2014-01-14 → 2026-05-29 | 12.4 | 8 | 54% | +2383% | -45% | -19% | -60% | -44% | +114% | +72% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 2 | 63% | +1997% | +621% | 65% | -53% | -9% | +694% | +191% |
| DPLM.L | 2010-11-18 → 2026-12-31 | 16.1 | 14 | 53% | +1991% | +91% | 21% | -48% | -22% | +131% | +16% |
| BEAN.SW | 2010-08-09 → 2026-10-30 | 16.2 | 3 | 18% | +1897% | +90% | 21% | -48% | -11% | +47% | +250% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 9 | 50% | +1819% | +148% | 31% | -77% | -20% | +153% | +16% |
| ODFL | 2012-10-19 → 2023-06-30 | 10.7 | 2 | 33% | +1773% | +148% | 31% | -38% | +18% | +110% | +654% |
| RMS.PA | 2010-08-13 → 2025-07-23 | 14.9 | 15 | 59% | +1769% | +158% | 32% | -46% | -13% | +43% | +13% |
| SIKA.SW | 2009-07-31 → 2024-07-05 | 14.9 | 4 | 29% | +1734% | +168% | 34% | -52% | -7% | +95% | +16% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 12 | 61% | +1668% | +434% | 58% | -70% | -9% | +142% | +15% |
| 005935.KS | 2010-10-07 → 2026-11-11 | 16.1 | 3 | 10% | +1665% | -5% | -2% | -57% | -12% | +4% | +498% |
| 068270.KS | 2009-08-03 → 2026-12-31 | 17.4 | 7 | 18% | +1624% | -16% | -6% | -71% | -22% | +11% | +82% |
| HEI | 2012-12-12 → 2026-03-31 | 13.3 | 5 | 21% | +1582% | -3% | -1% | -58% | -22% | +23% | +90% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 78; median capture 24%, median share of time held 34%, median round trips 5, median re-buy price vs the previous exit +35.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 3 | 22% | +14479% | +467% | 35% | -76% | +1% | +257% | +1430% |
| CSU.TO | 2009-05-08 → 2025-07-23 | 16.2 | 8 | 58% | +14338% | +1827% | 60% | -30% | +1% | +429% | +20% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 57% | +9097% | +1129% | 55% | -64% | -11% | +382% | +35% |
| TDG | 2008-01-03 → 2024-11-27 | 16.9 | 5 | 23% | +6968% | +83% | 14% | -63% | -10% | +127% | +164% |
| NFLX | 2010-02-03 → 2022-01-05 | 11.9 | 7 | 50% | +6313% | +135% | 21% | -82% | -28% | +130% | +37% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 3 | 31% | +6125% | +162% | 23% | -48% | -12% | +234% | +853% |
| 6857.T | 2012-06-29 → 2026-12-31 | 14.5 | 4 | 15% | +5138% | +103% | 18% | -59% | -16% | +82% | +159% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 6 | 20% | +5064% | +139% | 22% | -38% | -11% | +38% | +14% |
| MELI | 2010-04-19 → 2025-08-14 | 15.3 | 16 | 40% | +4761% | +2% | 1% | -69% | -27% | +37% | +23% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 10 | 51% | +4031% | +680% | 55% | -53% | -16% | +153% | +18% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 12 | 38% | +3999% | +4% | 1% | -59% | -27% | +47% | +17% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 6 | 47% | +3634% | +48% | 11% | -66% | -27% | +125% | +50% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 11 | 40% | +3268% | +71% | 15% | -64% | -17% | +139% | +27% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 34% | +2740% | +41% | 10% | -54% | -18% | +109% | +14% |
| FIX | 2020-10-13 → 2026-08-31 | 5.9 | 3 | 55% | +2715% | +665% | 61% | -46% | -9% | +210% | +109% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 33% | +2436% | +385% | 49% | -66% | -22% | +412% | +22% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 4 | 17% | +2385% | -35% | -13% | -65% | -21% | +5% | +358% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 22% | +2059% | -36% | -14% | -73% | -34% | +34% | +1100% |
| DPLM.L | 2010-11-18 → 2026-11-19 | 16.0 | 17 | 47% | +1904% | +10% | 3% | -48% | -19% | +25% | +16% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 48% | +1826% | +69% | 18% | -51% | -19% | +83% | +20% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 46% | +1819% | +88% | 21% | -77% | -20% | +71% | +22% |
| SIKA.SW | 2009-07-31 → 2024-07-05 | 14.9 | 4 | 25% | +1734% | +204% | 38% | -52% | -7% | +95% | +16% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| 005935.KS | 2010-10-07 → 2026-11-11 | 16.1 | 3 | 10% | +1665% | -5% | -2% | -57% | -12% | +4% | +498% |
| 068270.KS | 2009-08-03 → 2026-12-31 | 17.4 | 7 | 13% | +1624% | +7% | 2% | -71% | -12% | +11% | +73% |
| TSLA | 2014-02-13 → 2022-10-31 | 8.7 | 3 | 33% | +1610% | +4% | 1% | -61% | -5% | +13% | +507% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +248% | 44% | -51% | -14% | +112% | +12% |
| SHOP.TO | 2017-08-25 → 2026-12-31 | 9.3 | 7 | 50% | +1550% | +695% | 74% | -85% | -23% | +532% | +19% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 34% | +1506% | +84% | 22% | -33% | -7% | +76% | +9% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 78; median capture 25%, median share of time held 33%, median round trips 5, median re-buy price vs the previous exit +36.0% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 3 | 22% | +14479% | +494% | 36% | -76% | +1% | +274% | +1428% |
| CSU.TO | 2009-05-08 → 2025-07-23 | 16.2 | 8 | 58% | +14338% | +1827% | 60% | -30% | +1% | +429% | +20% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 56% | +9097% | +1146% | 56% | -64% | -11% | +389% | +35% |
| TDG | 2008-01-03 → 2024-11-27 | 16.9 | 5 | 23% | +6968% | +83% | 14% | -63% | -10% | +127% | +164% |
| NFLX | 2010-02-03 → 2022-01-05 | 11.9 | 7 | 49% | +6313% | +385% | 38% | -82% | -28% | +173% | +37% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 3 | 31% | +6125% | +162% | 23% | -48% | -12% | +234% | +853% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 6 | 20% | +5064% | +139% | 22% | -38% | -11% | +38% | +14% |
| MELI | 2010-04-19 → 2025-08-14 | 15.3 | 16 | 40% | +4761% | +2% | 1% | -69% | -27% | +37% | +23% |
| 6857.T | 2012-06-29 → 2026-11-20 | 14.4 | 4 | 14% | +4658% | +84% | 16% | -59% | -19% | +82% | +159% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 10 | 51% | +4031% | +680% | 55% | -53% | -16% | +153% | +18% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 12 | 38% | +3999% | +4% | 1% | -59% | -27% | +47% | +17% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 6 | 45% | +3634% | +91% | 18% | -66% | -15% | +125% | +50% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 11 | 40% | +3268% | +71% | 15% | -64% | -17% | +139% | +27% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 22% | +3042% | +665% | 59% | -72% | +27% | +158% | +125% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 34% | +2740% | +41% | 10% | -54% | -18% | +109% | +14% |
| FIX | 2020-10-13 → 2026-08-31 | 5.9 | 3 | 55% | +2715% | +665% | 61% | -46% | -9% | +210% | +109% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 33% | +2436% | +385% | 49% | -66% | -22% | +412% | +22% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 4 | 17% | +2385% | -35% | -13% | -65% | -21% | +5% | +358% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| 003670.KS | 2011-04-25 → 2023-09-25 | 12.4 | 2 | 12% | +1965% | +92% | 22% | -62% | +2% | +88% | +975% |
| DPLM.L | 2010-11-18 → 2026-11-19 | 16.0 | 17 | 47% | +1904% | +10% | 3% | -48% | -19% | +25% | +16% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 48% | +1826% | +69% | 18% | -51% | -19% | +83% | +20% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 46% | +1819% | +88% | 21% | -77% | -20% | +71% | +22% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 29% | +1738% | +12% | 4% | -61% | -5% | +13% | +507% |
| SIKA.SW | 2009-07-31 → 2024-07-05 | 14.9 | 4 | 25% | +1734% | +204% | 38% | -52% | -7% | +95% | +16% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| 005935.KS | 2010-10-07 → 2026-11-11 | 16.1 | 3 | 10% | +1665% | -5% | -2% | -57% | -12% | +4% | +498% |
| 068270.KS | 2009-08-03 → 2026-12-31 | 17.4 | 7 | 13% | +1624% | +7% | 2% | -71% | -12% | +11% | +73% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +248% | 44% | -51% | -14% | +112% | +12% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 81; median capture 28%, median share of time held 34%, median round trips 5, median re-buy price vs the previous exit +36.2% (100% of re-entries above the exit price), median worst stock drawdown in the span -57% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 6 | 35% | +14479% | +2127% | 62% | -76% | -20% | +660% | +15% |
| CSU.TO | 2009-05-08 → 2025-07-23 | 16.2 | 8 | 57% | +14338% | +1786% | 59% | -30% | +1% | +429% | +20% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 53% | +9097% | +936% | 52% | -64% | -11% | +307% | +35% |
| TDG | 2008-01-03 → 2024-11-27 | 16.9 | 6 | 31% | +6968% | +166% | 23% | -63% | -10% | +127% | +58% |
| NFLX | 2010-02-03 → 2022-01-05 | 11.9 | 7 | 49% | +6313% | +385% | 38% | -82% | -28% | +173% | +37% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 3 | 31% | +6125% | +162% | 23% | -48% | -12% | +234% | +853% |
| NVDA | 2017-05-16 → 2026-11-05 | 9.5 | 6 | 49% | +5296% | +252% | 32% | -66% | -15% | +187% | +48% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 5 | 15% | +5064% | +100% | 18% | -38% | -11% | +41% | +189% |
| MELI | 2010-04-19 → 2025-08-14 | 15.3 | 16 | 40% | +4761% | +7% | 2% | -69% | -27% | +37% | +23% |
| 6857.T | 2012-06-29 → 2026-11-20 | 14.4 | 4 | 14% | +4658% | +84% | 16% | -59% | -19% | +82% | +159% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 48% | +4069% | +362% | 41% | -52% | -27% | +201% | +33% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 10 | 50% | +4031% | +822% | 60% | -53% | -11% | +175% | +11% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 13 | 35% | +3999% | -35% | -12% | -59% | -27% | +45% | +17% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 10 | 35% | +3268% | +59% | 13% | -64% | -24% | +139% | +37% |
| RHM.DE | 2010-12-23 → 2025-11-20 | 14.9 | 2 | 5% | +3215% | -22% | -7% | -65% | -16% | -8% | +4156% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 22% | +3042% | +665% | 59% | -72% | +27% | +158% | +125% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 3 | 55% | +2985% | +738% | 62% | -46% | -9% | +240% | +109% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 34% | +2740% | +41% | 10% | -54% | -18% | +109% | +14% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 7 | 31% | +2436% | +339% | 46% | -66% | -22% | +312% | +21% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 4 | 17% | +2385% | -35% | -13% | -65% | -21% | +5% | +358% |
| RMS.PA | 2009-09-14 → 2025-07-23 | 15.9 | 18 | 44% | +2134% | +52% | 13% | -46% | -13% | +43% | +15% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| 003670.KS | 2011-04-25 → 2023-09-25 | 12.4 | 2 | 12% | +1965% | +92% | 22% | -62% | +2% | +88% | +975% |
| DPLM.L | 2010-11-18 → 2026-11-19 | 16.0 | 17 | 46% | +1904% | +14% | 4% | -48% | -19% | +25% | +15% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 48% | +1826% | +69% | 18% | -51% | -19% | +83% | +20% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 11 | 49% | +1819% | +74% | 19% | -77% | -20% | +71% | +23% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 29% | +1738% | +12% | 4% | -61% | -5% | +13% | +507% |
| SIKA.SW | 2009-07-31 → 2024-07-05 | 14.9 | 4 | 25% | +1734% | +204% | 38% | -52% | -7% | +95% | +16% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 13 | 54% | +1668% | +219% | 40% | -70% | -18% | +143% | +19% |
| 005935.KS | 2010-10-07 → 2026-11-11 | 16.1 | 3 | 10% | +1665% | -5% | -2% | -57% | -12% | +4% | +498% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 22, 2009: 33, 2010: 41, 2011: 46, 2012: 72, 2013: 55, 2014: 57, 2015: 78, 2016: 72, 2017: 77, 2018: 84, 2019: 80, 2020: 75, 2021: 95, 2022: 98, 2023: 60, 2024: 75, 2025: 94, 2026: 93. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AMZN | 2008-11-28 | 2021-06-30 | 117 | 2008, 2009, 2010, 2011, 2012, 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| TDG | 2008-11-28 | 2025-10-31 | 111 | 2008, 2009, 2010, 2012, 2013, 2014, 2015, 2016, 2017, 2019, 2020, 2024, 2025 |
| CSU.TO | 2010-05-31 | 2025-09-30 | 111 | 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2020, 2021, 2024, 2025 |
| BKNG | 2008-11-28 | 2025-11-28 | 98 | 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2015, 2024, 2025 |
| NFLX | 2010-01-29 | 2020-01-31 | 96 | 2010, 2011, 2012, 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| MPWR | 2009-02-27 | 2025-01-31 | 92 | 2009, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| MELI | 2010-12-31 | 2025-10-31 | 91 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| LOTB.BR | 2008-11-28 | 2025-03-31 | 91 | 2008, 2009, 2010, 2013, 2015, 2016, 2017, 2021, 2022, 2023, 2024, 2025 |
| AXON | 2013-07-31 | 2026-04-30 | 90 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| NVDA | 2017-04-28 | 2026-11-30 | 87 | 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026 |
| ANET | 2017-07-31 | 2026-12-31 | 82 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| URI | 2012-09-28 | 2025-09-30 | 75 | 2012, 2013, 2014, 2015, 2018, 2022, 2023, 2024, 2025 |
| 2382.HK | 2014-04-30 | 2022-02-28 | 75 | 2014, 2015, 2016, 2017, 2018, 2019, 2021, 2022 |
| CPRT | 2008-11-28 | 2024-11-29 | 73 | 2008, 2009, 2017, 2018, 2019, 2020, 2021, 2023, 2024 |
| DXCM | 2014-02-28 | 2022-03-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| SHOP.TO | 2017-12-29 | 2026-06-30 | 69 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| ADBE | 2016-05-31 | 2021-12-31 | 68 | 2016, 2017, 2018, 2019, 2020, 2021 |
| AVGO | 2014-11-28 | 2026-12-31 | 67 | 2014, 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| ULTA | 2010-08-31 | 2023-07-31 | 67 | 2010, 2011, 2012, 2013, 2016, 2017, 2022, 2023 |
| FTNT | 2012-06-29 | 2023-10-31 | 66 | 2012, 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2023 |
| PANW | 2015-06-30 | 2025-08-29 | 66 | 2015, 2016, 2019, 2020, 2022, 2023, 2024, 2025 |
| REGN | 2011-10-31 | 2024-03-29 | 65 | 2011, 2012, 2013, 2014, 2015, 2016, 2023, 2024 |
| GMAB.CO | 2014-01-31 | 2022-03-31 | 65 | 2014, 2015, 2016, 2017, 2018, 2020, 2021, 2022 |
| MC.PA | 2011-06-30 | 2023-08-31 | 64 | 2011, 2012, 2018, 2019, 2020, 2021, 2022, 2023 |
| 6920.T | 2017-06-30 | 2023-02-28 | 64 | 2017, 2018, 2019, 2020, 2021, 2022, 2023 |
| NVMI.TA | 2017-10-31 | 2026-12-31 | 64 | 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026 |
| REA.AX | 2010-01-29 | 2015-03-31 | 63 | 2010, 2011, 2012, 2013, 2014, 2015 |
| BEAN.SW | 2010-04-30 | 2026-09-30 | 63 | 2010, 2011, 2012, 2017, 2018, 2020, 2021, 2025, 2026 |
| AAPL | 2008-11-28 | 2016-06-30 | 63 | 2008, 2009, 2010, 2011, 2012, 2013, 2015, 2016 |
| DOL.TO | 2012-12-31 | 2026-04-30 | 63 | 2012, 2013, 2014, 2016, 2017, 2018, 2023, 2024, 2025, 2026 |
| 0700.HK | 2014-01-31 | 2019-03-29 | 63 | 2014, 2015, 2016, 2017, 2018, 2019 |
| RMS.PA | 2008-11-28 | 2024-10-31 | 62 | 2008, 2009, 2010, 2012, 2013, 2021, 2022, 2023, 2024 |
| NOW | 2015-04-30 | 2025-09-30 | 62 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| VEEV | 2017-02-28 | 2022-02-28 | 61 | 2017, 2018, 2019, 2020, 2021, 2022 |
| ISRG | 2008-11-28 | 2025-08-29 | 61 | 2008, 2009, 2011, 2012, 2013, 2017, 2018, 2019, 2020, 2024, 2025 |
| ERF.PA | 2012-05-31 | 2022-05-31 | 59 | 2012, 2013, 2014, 2017, 2018, 2021, 2022 |
| EVO.ST | 2017-10-31 | 2022-08-31 | 59 | 2017, 2018, 2019, 2020, 2021, 2022 |
| HEI | 2011-10-31 | 2026-02-27 | 58 | 2011, 2012, 2017, 2018, 2019, 2020, 2023, 2025, 2026 |
| NEM.DE | 2015-08-31 | 2021-01-29 | 57 | 2015, 2016, 2017, 2018, 2019, 2020, 2021 |
| 7453.T | 2014-12-31 | 2026-12-31 | 56 | 2014, 2015, 2016, 2017, 2024, 2025, 2026 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 14, 2009: 22, 2010: 26, 2011: 26, 2012: 34, 2013: 33, 2014: 41, 2015: 62, 2016: 58, 2017: 53, 2018: 54, 2019: 57, 2020: 51, 2021: 66, 2022: 66, 2023: 31, 2024: 44, 2025: 61, 2026: 65. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AMZN | 2008-11-28 | 2021-06-30 | 117 | 2008, 2009, 2010, 2011, 2012, 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| CSU.TO | 2010-05-31 | 2025-09-30 | 111 | 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2020, 2021, 2024, 2025 |
| NFLX | 2010-01-29 | 2020-01-31 | 96 | 2010, 2011, 2012, 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| MELI | 2010-12-31 | 2025-10-31 | 91 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| BKNG | 2008-11-28 | 2025-02-28 | 87 | 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2015, 2024, 2025 |
| TDG | 2012-01-31 | 2025-10-31 | 78 | 2012, 2013, 2014, 2015, 2016, 2017, 2020, 2025 |
| 2382.HK | 2014-04-30 | 2022-02-28 | 75 | 2014, 2015, 2016, 2017, 2018, 2019, 2021, 2022 |
| AXON | 2014-11-28 | 2026-04-30 | 74 | 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| DXCM | 2014-02-28 | 2022-03-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| NVDA | 2017-07-31 | 2026-11-30 | 69 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| LOTB.BR | 2015-12-31 | 2025-03-31 | 66 | 2015, 2016, 2017, 2021, 2022, 2023, 2024, 2025 |
| MPWR | 2015-06-30 | 2022-11-30 | 65 | 2015, 2016, 2017, 2018, 2019, 2021, 2022 |
| ANET | 2017-07-31 | 2026-12-31 | 64 | 2017, 2018, 2019, 2024, 2025, 2026 |
| REA.AX | 2010-01-29 | 2015-03-31 | 63 | 2010, 2011, 2012, 2013, 2014, 2015 |
| AAPL | 2008-11-28 | 2016-06-30 | 63 | 2008, 2009, 2010, 2011, 2012, 2013, 2015, 2016 |
| ERF.PA | 2012-05-31 | 2022-05-31 | 59 | 2012, 2013, 2014, 2017, 2018, 2021, 2022 |
| NOW | 2015-07-31 | 2025-09-30 | 59 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| SHOP.TO | 2018-10-31 | 2026-06-30 | 59 | 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| VEEV | 2017-05-31 | 2022-02-28 | 58 | 2017, 2018, 2019, 2020, 2021, 2022 |
| ULTA | 2010-08-31 | 2017-09-29 | 58 | 2010, 2011, 2012, 2013, 2016, 2017 |
| AVGO | 2015-04-30 | 2026-12-31 | 56 | 2015, 2016, 2017, 2018, 2025, 2026 |
| TSLA | 2013-11-29 | 2023-01-31 | 53 | 2013, 2014, 2015, 2016, 2020, 2021, 2022, 2023 |
| PME.AX | 2021-04-30 | 2026-04-30 | 52 | 2021, 2022, 2023, 2024, 2025, 2026 |
| FTNT | 2015-11-30 | 2023-10-31 | 52 | 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| EVO.ST | 2018-07-31 | 2022-08-31 | 50 | 2018, 2019, 2020, 2021, 2022 |
| 068270.KS | 2012-01-31 | 2019-04-30 | 48 | 2012, 2013, 2015, 2016, 2017, 2018, 2019 |
| 0700.HK | 2015-04-30 | 2019-03-29 | 48 | 2015, 2016, 2017, 2018, 2019 |
| ADBE | 2017-10-31 | 2021-09-30 | 48 | 2017, 2018, 2019, 2020, 2021 |
| FIX | 2023-02-28 | 2026-12-31 | 47 | 2023, 2024, 2025, 2026 |
| DPLM.L | 2011-03-31 | 2026-12-31 | 46 | 2011, 2012, 2013, 2014, 2021, 2022, 2026 |
| DOL.TO | 2013-05-31 | 2024-05-31 | 46 | 2013, 2014, 2016, 2017, 2018, 2023, 2024 |
| PANW | 2015-11-30 | 2025-06-30 | 46 | 2015, 2016, 2019, 2020, 2022, 2023, 2024, 2025 |
| CMG | 2010-12-31 | 2022-05-31 | 45 | 2010, 2011, 2012, 2015, 2020, 2021, 2022 |
| 003230.KS | 2018-07-31 | 2026-12-31 | 45 | 2018, 2019, 2023, 2024, 2025, 2026 |
| NTRA | 2021-01-29 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| INCY | 2011-10-31 | 2017-03-31 | 43 | 2011, 2012, 2014, 2015, 2016, 2017 |
| TEAM | 2018-12-31 | 2022-05-31 | 42 | 2018, 2019, 2020, 2021, 2022 |
| UTHR | 2008-11-28 | 2016-01-29 | 42 | 2008, 2009, 2010, 2014, 2015, 2016 |
| CRM | 2010-01-29 | 2020-11-30 | 42 | 2010, 2011, 2012, 2019, 2020 |
| FTAI | 2018-06-29 | 2026-10-30 | 41 | 2018, 2024, 2025, 2026 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 9, 2009: 17, 2010: 15, 2011: 18, 2012: 19, 2013: 20, 2014: 23, 2015: 22, 2016: 21, 2017: 21, 2018: 22, 2019: 19, 2020: 16, 2021: 13, 2022: 27, 2023: 23, 2024: 21, 2025: 19, 2026: 21. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NFLX | 2010-01-29 | 2019-04-30 | 51 | 2010, 2011, 2014, 2015, 2016, 2017, 2018, 2019 |
| BKNG | 2008-11-28 | 2013-11-29 | 45 | 2008, 2009, 2010, 2011, 2012, 2013 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 40 | 2014, 2015, 2016, 2017, 2018 |
| TSLA | 2013-11-29 | 2022-09-30 | 39 | 2013, 2014, 2015, 2020, 2021, 2022 |
| NVDA | 2017-07-31 | 2025-03-31 | 37 | 2017, 2018, 2021, 2022, 2024, 2025 |
| REA.AX | 2010-01-29 | 2014-08-29 | 36 | 2010, 2011, 2013, 2014 |
| DXCM | 2014-02-28 | 2020-07-31 | 36 | 2014, 2015, 2016, 2019, 2020 |
| CSU.TO | 2010-06-30 | 2016-02-29 | 35 | 2010, 2011, 2012, 2013, 2014, 2015, 2016 |
| AMZN | 2008-12-31 | 2018-08-31 | 35 | 2008, 2009, 2010, 2011, 2016, 2017, 2018 |
| ULTA | 2010-09-30 | 2017-01-31 | 35 | 2010, 2011, 2012, 2013, 2016, 2017 |
| SHOP.TO | 2018-10-31 | 2021-11-30 | 33 | 2018, 2019, 2020, 2021 |
| 196170.KQ | 2019-12-31 | 2025-01-31 | 30 | 2019, 2020, 2021, 2024, 2025 |
| 6920.T | 2019-10-31 | 2022-02-28 | 29 | 2019, 2020, 2021, 2022 |
| 068270.KS | 2012-06-29 | 2019-02-28 | 29 | 2012, 2016, 2018, 2019 |
| HTHT | 2016-11-30 | 2019-03-29 | 28 | 2016, 2017, 2018, 2019 |
| 003230.KS | 2018-07-31 | 2026-02-27 | 25 | 2018, 2023, 2024, 2025, 2026 |
| FIX | 2023-02-28 | 2026-07-31 | 25 | 2023, 2024, 2026 |
| EVO.ST | 2018-07-31 | 2022-01-31 | 25 | 2018, 2020, 2021, 2022 |
| AAPL | 2008-11-28 | 2012-11-30 | 24 | 2008, 2009, 2010, 2011, 2012 |
| ILMN | 2008-11-28 | 2015-03-31 | 24 | 2008, 2009, 2014, 2015 |
| AXON | 2014-12-31 | 2024-08-30 | 24 | 2014, 2015, 2019, 2020, 2024 |
| ERF.PA | 2012-05-31 | 2014-03-31 | 23 | 2012, 2013, 2014 |
| PLTR | 2024-10-31 | 2026-12-31 | 23 | 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2024-06-28 | 23 | 2017, 2018, 2024 |
| MELI | 2010-12-31 | 2020-11-30 | 21 | 2010, 2011, 2017, 2018, 2019, 2020 |
| 003670.KS | 2011-11-30 | 2024-03-29 | 21 | 2011, 2012, 2022, 2023, 2024 |
| CMG | 2010-12-31 | 2012-06-29 | 18 | 2010, 2011, 2012 |
| AVGO | 2015-04-30 | 2016-09-30 | 18 | 2015, 2016 |
| VEEV | 2017-05-31 | 2020-04-30 | 18 | 2017, 2018, 2019, 2020 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| TWLO | 2019-04-30 | 2020-09-30 | 17 | 2019, 2020 |
| PANW | 2015-11-30 | 2023-04-28 | 17 | 2015, 2016, 2022, 2023 |
| FTAI | 2024-01-31 | 2025-05-30 | 17 | 2024, 2025 |
| FTNT | 2019-11-29 | 2023-05-31 | 17 | 2019, 2022, 2023 |
| REGN | 2012-12-31 | 2015-01-30 | 17 | 2012, 2013, 2014, 2015 |
| TEAM | 2018-12-31 | 2020-05-29 | 17 | 2018, 2019, 2020 |
| TFII.TO | 2013-01-31 | 2023-03-31 | 15 | 2013, 2022, 2023 |
| 090430.KS | 2015-04-30 | 2016-06-30 | 15 | 2015, 2016 |
| CRDO | 2025-06-30 | 2026-10-30 | 15 | 2025, 2026 |
| TDG | 2012-06-29 | 2020-02-28 | 15 | 2012, 2013, 2020 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 9, 2009: 17, 2010: 15, 2011: 18, 2012: 19, 2013: 20, 2014: 23, 2015: 22, 2016: 21, 2017: 21, 2018: 22, 2019: 19, 2020: 16, 2021: 13, 2022: 27, 2023: 23, 2024: 21, 2025: 19, 2026: 21. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NFLX | 2010-01-29 | 2019-04-30 | 51 | 2010, 2011, 2014, 2015, 2016, 2017, 2018, 2019 |
| BKNG | 2008-11-28 | 2013-11-29 | 45 | 2008, 2009, 2010, 2011, 2012, 2013 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 40 | 2014, 2015, 2016, 2017, 2018 |
| TSLA | 2013-11-29 | 2022-09-30 | 39 | 2013, 2014, 2015, 2020, 2021, 2022 |
| NVDA | 2017-07-31 | 2025-03-31 | 37 | 2017, 2018, 2021, 2022, 2024, 2025 |
| REA.AX | 2010-01-29 | 2014-08-29 | 36 | 2010, 2011, 2013, 2014 |
| DXCM | 2014-02-28 | 2020-07-31 | 36 | 2014, 2015, 2016, 2019, 2020 |
| CSU.TO | 2010-06-30 | 2016-02-29 | 35 | 2010, 2011, 2012, 2013, 2014, 2015, 2016 |
| AMZN | 2008-12-31 | 2018-08-31 | 35 | 2008, 2009, 2010, 2011, 2016, 2017, 2018 |
| ULTA | 2010-09-30 | 2017-01-31 | 35 | 2010, 2011, 2012, 2013, 2016, 2017 |
| SHOP.TO | 2018-10-31 | 2021-11-30 | 33 | 2018, 2019, 2020, 2021 |
| 196170.KQ | 2019-12-31 | 2025-01-31 | 30 | 2019, 2020, 2021, 2024, 2025 |
| 6920.T | 2019-10-31 | 2022-02-28 | 29 | 2019, 2020, 2021, 2022 |
| 068270.KS | 2012-06-29 | 2019-02-28 | 29 | 2012, 2016, 2018, 2019 |
| HTHT | 2016-11-30 | 2019-03-29 | 28 | 2016, 2017, 2018, 2019 |
| 003230.KS | 2018-07-31 | 2026-02-27 | 25 | 2018, 2023, 2024, 2025, 2026 |
| FIX | 2023-02-28 | 2026-07-31 | 25 | 2023, 2024, 2026 |
| EVO.ST | 2018-07-31 | 2022-01-31 | 25 | 2018, 2020, 2021, 2022 |
| AAPL | 2008-11-28 | 2012-11-30 | 24 | 2008, 2009, 2010, 2011, 2012 |
| ILMN | 2008-11-28 | 2015-03-31 | 24 | 2008, 2009, 2014, 2015 |
| AXON | 2014-12-31 | 2024-08-30 | 24 | 2014, 2015, 2019, 2020, 2024 |
| ERF.PA | 2012-05-31 | 2014-03-31 | 23 | 2012, 2013, 2014 |
| PLTR | 2024-10-31 | 2026-12-31 | 23 | 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2024-06-28 | 23 | 2017, 2018, 2024 |
| MELI | 2010-12-31 | 2020-11-30 | 21 | 2010, 2011, 2017, 2018, 2019, 2020 |
| 003670.KS | 2011-11-30 | 2024-03-29 | 21 | 2011, 2012, 2022, 2023, 2024 |
| CMG | 2010-12-31 | 2012-06-29 | 18 | 2010, 2011, 2012 |
| AVGO | 2015-04-30 | 2016-09-30 | 18 | 2015, 2016 |
| VEEV | 2017-05-31 | 2020-04-30 | 18 | 2017, 2018, 2019, 2020 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| TWLO | 2019-04-30 | 2020-09-30 | 17 | 2019, 2020 |
| PANW | 2015-11-30 | 2023-04-28 | 17 | 2015, 2016, 2022, 2023 |
| FTAI | 2024-01-31 | 2025-05-30 | 17 | 2024, 2025 |
| FTNT | 2019-11-29 | 2023-05-31 | 17 | 2019, 2022, 2023 |
| REGN | 2012-12-31 | 2015-01-30 | 17 | 2012, 2013, 2014, 2015 |
| TEAM | 2018-12-31 | 2020-05-29 | 17 | 2018, 2019, 2020 |
| TFII.TO | 2013-01-31 | 2023-03-31 | 15 | 2013, 2022, 2023 |
| 090430.KS | 2015-04-30 | 2016-06-30 | 15 | 2015, 2016 |
| CRDO | 2025-06-30 | 2026-10-30 | 15 | 2025, 2026 |
| TDG | 2012-06-29 | 2020-02-28 | 15 | 2012, 2013, 2020 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 11, 2009: 21, 2010: 19, 2011: 22, 2012: 21, 2013: 19, 2014: 22, 2015: 21, 2016: 19, 2017: 20, 2018: 21, 2019: 19, 2020: 18, 2021: 16, 2022: 28, 2023: 27, 2024: 24, 2025: 19, 2026: 21. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| 6920.T | 2017-06-30 | 2023-01-31 | 52 | 2017, 2018, 2019, 2020, 2021, 2022, 2023 |
| NVDA | 2017-04-28 | 2025-01-31 | 44 | 2017, 2018, 2021, 2022, 2023, 2024, 2025 |
| SHOP.TO | 2017-12-29 | 2021-11-30 | 43 | 2017, 2018, 2019, 2020, 2021 |
| NFLX | 2010-01-29 | 2019-02-28 | 41 | 2010, 2011, 2014, 2015, 2016, 2017, 2018, 2019 |
| BKNG | 2008-11-28 | 2012-06-29 | 40 | 2008, 2009, 2010, 2011, 2012 |
| TSLA | 2013-11-29 | 2022-09-30 | 39 | 2013, 2014, 2015, 2020, 2021, 2022 |
| 2382.HK | 2014-04-30 | 2018-07-31 | 36 | 2014, 2015, 2016, 2017, 2018 |
| ULTA | 2010-11-30 | 2023-04-28 | 36 | 2010, 2011, 2012, 2013, 2016, 2017, 2022, 2023 |
| GMAB.CO | 2014-01-31 | 2017-06-30 | 33 | 2014, 2015, 2016, 2017 |
| REA.AX | 2010-01-29 | 2014-05-30 | 31 | 2010, 2011, 2013, 2014 |
| 196170.KQ | 2019-12-31 | 2025-01-31 | 29 | 2019, 2020, 2021, 2024, 2025 |
| ANET | 2017-09-29 | 2024-01-31 | 29 | 2017, 2018, 2022, 2023, 2024 |
| DXCM | 2014-02-28 | 2020-07-31 | 28 | 2014, 2015, 2016, 2019, 2020 |
| REGN | 2011-10-31 | 2014-01-31 | 27 | 2011, 2012, 2013, 2014 |
| AMZN | 2008-12-31 | 2017-04-28 | 25 | 2008, 2009, 2010, 2016, 2017 |
| GILD | 2008-11-28 | 2014-09-30 | 24 | 2008, 2009, 2013, 2014 |
| HTHT | 2016-11-30 | 2019-03-29 | 24 | 2016, 2017, 2018, 2019 |
| EVO.ST | 2018-10-31 | 2021-12-31 | 23 | 2018, 2020, 2021 |
| ILMN | 2008-12-31 | 2015-02-27 | 22 | 2008, 2009, 2014, 2015 |
| ERF.PA | 2012-05-31 | 2014-02-28 | 22 | 2012, 2013, 2014 |
| AVGO | 2014-11-28 | 2016-09-30 | 21 | 2014, 2015, 2016 |
| PLTR | 2024-10-31 | 2026-12-31 | 21 | 2024, 2025, 2026 |
| AXON | 2013-08-30 | 2024-04-30 | 21 | 2013, 2014, 2015, 2019, 2020, 2024 |
| NEM.DE | 2015-09-30 | 2019-01-31 | 20 | 2015, 2016, 2017, 2019 |
| TEAM | 2018-08-31 | 2020-04-30 | 20 | 2018, 2019, 2020 |
| WTC.AX | 2018-11-30 | 2023-07-31 | 19 | 2018, 2019, 2022, 2023 |
| PANW | 2015-06-30 | 2023-07-31 | 19 | 2015, 2016, 2022, 2023 |
| 068270.KS | 2011-11-30 | 2018-12-31 | 18 | 2011, 2016, 2018 |
| PNDORA.CO | 2014-03-31 | 2016-02-29 | 18 | 2014, 2015, 2016 |
| APP | 2024-11-29 | 2026-05-29 | 18 | 2024, 2025, 2026 |
| FIX | 2023-02-28 | 2026-06-30 | 18 | 2023, 2024, 2026 |
| 003230.KS | 2018-07-31 | 2025-09-30 | 18 | 2018, 2023, 2024, 2025 |
| TWLO | 2019-04-30 | 2020-09-30 | 17 | 2019, 2020 |
| LOTB.BR | 2009-01-30 | 2016-12-30 | 17 | 2009, 2010, 2016 |
| CMG | 2011-02-28 | 2012-06-29 | 16 | 2011, 2012 |
| CRDO | 2025-02-28 | 2026-10-30 | 16 | 2025, 2026 |
| CSU.TO | 2011-09-30 | 2014-03-31 | 16 | 2011, 2012, 2013, 2014 |
| 003670.KS | 2011-11-30 | 2024-02-29 | 16 | 2011, 2012, 2022, 2023, 2024 |
| TDG | 2008-11-28 | 2013-03-29 | 16 | 2008, 2009, 2010, 2012, 2013 |
| FTAI | 2023-12-29 | 2025-04-30 | 16 | 2023, 2024, 2025 |

**Stock-level V-shape channel** (the storm rule's credit gate — HY OAS +1.5 points since the index peak, then 5% under its 1-month high — with each stock's own confirmation, stop and exit; a fall of 25%+ from the stock's own peak; one trade per stock per episode). Leverage variants: 1x all; 2x on the list's quality top quartile; 2x all; 3x top quartile; 3x top quartile + 2x rest; stop-sized (3x if the stop is within 5%, else 2x).

Episodes for G15.Q75.G67 (names on the list at entry; returns unlevered, per trade):

| Episode (index peak) | Trades | via third / double bottom | Median fall | Median stop gap | Win rate | Avg return | Median return | Stopped | Exit at peak | Kept on at 1x after | Top-quartile names | Median days |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018-08-29 | 35 | 20 / 15 | 40% | 6.3% | 57% | +17.2% | +17.0% | 15 | 17 | 13 | 7 | 77 |
| 2020-02-19 | 53 | 44 / 9 | 38% | 6.2% | 64% | +21.4% | +25.3% | 19 | 32 | 16 | 13 | 30 |
| 2025-02-19 | 45 | 30 / 15 | 40% | 5.1% | 49% | +19.2% | -0.7% | 23 | 21 | 16 | 8 | 41 |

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
| 2018-08-29 | MCHP | 43.78 (2018-06-06) | 26.09 (2018-10-24) | 40% | third | 2019-01-10, 32.77 | 2.4% | 2019-01-14, 31.76 | stop | -3.1% |  | 1x |
| 2018-08-29 | 0700.HK | 53.12 (2018-01-23) | 28.20 (2018-10-30) | 47% | third | 2019-01-10, 36.82 | 0.8% | 2019-01-14, 36.00 | stop | -2.2% |  | 1x |
| 2018-08-29 | 6669.TW | 4.34 (2018-06-18) | 1.61 (2018-10-11) | 63% | third | 2019-01-11, 2.69 | 6.4% | 2019-10-14, 4.39 | peak | +63.3% |  | 1x |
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
| 2018-08-29 | COHR | 52.95 (2018-01-19) | 29.58 (2018-12-24) | 44% | db | 2019-01-31, 37.96 | 21.7% | 2019-11-14, 29.25 | stop | -22.9% |  | 1x |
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
| 2020-02-19 | IHG.L | 0.89 (2019-07-29) | 0.35 (2020-03-19) | 60% | third | 2020-03-31, 0.55 | 3.8% | 2020-04-01, 0.49 | stop | -10.1% |  | 1x |
| 2020-02-19 | DPLM.L | 27.72 (2020-02-19) | 15.19 (2020-03-19) | 45% | third | 2020-03-31, 19.95 | 2.9% | 2020-04-01, 18.58 | stop | -6.8% |  | 1x |
| 2020-02-19 | HLMA.L | 29.01 (2020-02-06) | 19.37 (2020-03-23) | 33% | third | 2020-03-31, 23.75 | 4.9% | 2020-04-06, 22.58 | stop | -5.0% |  | 1x |
| 2020-02-19 | EVO.ST | 42.10 (2020-02-19) | 27.03 (2020-03-19) | 36% | third | 2020-03-31, 33.36 | 3.9% | 2020-04-14, 45.45 | peak | +36.2% | yes | 2x |
| 2020-02-19 | GMAB.CO | 242.38 (2020-02-11) | 171.59 (2020-03-16) | 29% | third | 2020-03-31, 203.39 | 4.0% | 2020-05-01, 245.20 | peak | +20.6% | yes | 2x |
| 2020-02-19 | 196170.KQ | 17.77 (2020-02-14) | 10.02 (2020-03-19) | 44% | third | 2020-03-31, 14.32 | 12.0% | 2020-05-04, 20.76 | peak | +45.0% |  | 1x |
| 2020-02-19 | 035420.KS | 160.88 (2020-01-16) | 110.82 (2020-03-23) | 31% | third | 2020-03-31, 135.12 | 5.6% | 2020-05-06, 168.70 | peak | +24.9% |  | 1x |
| 2020-02-19 | NTRA | 40.40 (2019-11-19) | 17.27 (2020-03-18) | 57% | third | 2020-03-31, 29.86 | 16.3% | 2020-05-07, 43.51 | peak | +45.7% |  | 1x |
| 2020-02-19 | 3690.HK | 14.67 (2020-01-15) | 9.33 (2020-03-19) | 36% | third | 2020-03-31, 12.08 | 8.0% | 2020-05-13, 15.24 | peak | +26.2% |  | 1x |
| 2020-02-19 | CSL.AX | 205.89 (2020-02-19) | 140.95 (2020-03-20) | 32% | third | 2020-03-31, 165.82 | 1.9% | 2020-11-16, 209.20 | peak | +26.2% |  | 1x |
| 2020-02-19 | 035720.KS | 31.74 (2020-02-19) | 21.22 (2020-03-19) | 33% | third | 2020-04-03, 25.52 | 3.1% | 2020-05-06, 32.48 | peak | +27.2% |  | 1x |
| 2020-02-19 | GOOGL | 75.47 (2020-02-19) | 52.17 (2020-03-23) | 31% | db | 2020-04-06, 58.56 | 7.6% | 2020-07-10, 76.17 | peak | +30.1% |  | 1x |
| 2020-02-19 | INDU-A.ST | 23.43 (2020-02-14) | 14.88 (2020-03-18) | 37% | db | 2020-04-06, 17.38 | 14.3% | 2020-09-02, 23.43 | peak | +34.9% |  | 1x |
| 2020-02-19 | ZAL.DE | 52.79 (2020-02-19) | 31.55 (2020-03-23) | 40% | third | 2020-04-07, 41.30 | 6.5% | 2020-05-07, 57.77 | peak | +39.9% |  | 1x |
| 2020-02-19 | NEM.DE | 72.84 (2020-01-17) | 37.02 (2020-03-20) | 49% | third | 2020-04-07, 51.91 | 5.7% | 2020-05-28, 73.04 | peak | +40.7% |  | 1x |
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
| 2020-02-19 | INSM | 33.98 (2020-02-05) | 13.63 (2020-03-23) | 60% | db | 2020-04-17, 19.33 | 27.0% | 2020-09-16, 34.50 | peak | +78.5% |  | 1x |
| 2020-02-19 | P | 23.38 (2019-04-03) | 8.76 (2020-03-18) | 63% | third | 2020-04-27, 14.24 | 4.3% | 2020-05-01, 13.37 | stop | -6.1% |  | 1x |
| 2020-02-19 | SOON.SW | 234.52 (2020-02-14) | 134.80 (2020-03-23) | 43% | third | 2020-05-06, 171.74 | 2.2% | 2020-05-14, 166.53 | stop | -3.0% | yes | 2x |
| 2020-02-19 | WTC.AX | 25.83 (2019-09-09) | 5.99 (2020-03-19) | 77% | third | 2020-05-08, 12.74 | 1.1% | 2020-05-12, 12.37 | stop | -2.9% |  | 1x |
| 2020-02-19 | KRX.IR | 65.11 (2020-02-19) | 41.38 (2020-03-19) | 36% | third | 2020-05-08, 51.48 | 4.2% | 2020-07-06, 65.19 | peak | +26.6% |  | 1x |
| 2020-02-19 | FUTU | 17.90 (2019-04-01) | 8.02 (2020-03-23) | 55% | third | 2020-05-11, 11.83 | 4.3% | 2020-06-02, 18.22 | peak | +54.1% |  | 1x |
| 2020-02-19 | EL.PA | 141.09 (2020-01-17) | 90.51 (2020-04-01) | 36% | third | 2020-05-12, 107.44 | 0.1% | 2020-05-13, 103.20 | stop | -3.9% |  | 1x |
| 2020-02-19 | IPN.PA | 130.92 (2019-03-19) | 37.46 (2020-03-18) | 71% | third | 2020-05-21, 69.37 | 1.1% | 2021-05-21, 97.20 | time | +40.1% | yes | 2x |
| 2020-02-19 | TDG | 546.83 (2020-01-23) | 204.29 (2020-03-18) | 63% | third | 2020-05-27, 361.86 | 12.0% | 2021-05-26, 516.17 | time | +42.6% |  | 1x |
| 2025-02-19 | 278470.KS | 55.97 (2024-06-26) | 36.27 (2025-02-20) | 35% | third | 2025-04-11, 45.16 | 5.1% | 2025-05-08, 68.11 | peak | +50.8% |  | 1x |
| 2025-02-19 | 196170.KQ | 245.06 (2024-11-11) | 176.79 (2025-04-07) | 28% | db | 2025-04-11, 198.23 | 9.3% | 2025-05-16, 174.67 | stop | -11.9% | yes | 2x |
| 2025-02-19 | CRWD | 113.84 (2025-02-18) | 77.21 (2025-03-10) | 32% | third | 2025-04-11, 94.47 | 5.3% | 2025-05-23, 113.90 | peak | +20.6% |  | 1x |
| 2025-02-19 | 7936.T | 24.10 (2025-02-18) | 18.06 (2025-04-07) | 25% | db | 2025-04-11, 19.98 | 7.6% | 2025-06-02, 24.31 | peak | +21.7% |  | 1x |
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
| 2025-02-19 | NVDA | 148.80 (2025-01-06) | 93.92 (2025-04-04) | 37% | db | 2025-04-25, 110.55 | 12.7% | 2025-06-25, 153.69 | peak | +39.0% | yes | 2x |
| 2025-02-19 | PME.AX | 187.49 (2025-02-19) | 105.29 (2025-04-07) | 44% | third | 2025-04-25, 133.38 | 0.5% | 2025-07-03, 201.16 | peak | +50.8% | yes | 2x |
| 2025-02-19 | NU | 15.89 (2024-11-11) | 9.60 (2025-04-04) | 40% | third | 2025-04-25, 12.01 | 2.6% | 2025-09-15, 15.91 | peak | +32.5% |  | 1x |
| 2025-02-19 | 402340.KS | 77.05 (2024-07-11) | 50.54 (2025-04-09) | 34% | third | 2025-04-28, 60.24 | 1.4% | 2025-05-28, 78.60 | peak | +30.5% | yes | 2x |
| 2025-02-19 | SOFI | 18.03 (2025-01-23) | 9.50 (2025-04-08) | 47% | third | 2025-04-28, 13.20 | 6.5% | 2025-06-30, 18.21 | peak | +38.0% |  | 1x |
| 2025-02-19 | FIX | 547.07 (2025-01-22) | 295.15 (2025-04-04) | 46% | third | 2025-04-28, 392.59 | 3.4% | 2025-07-17, 548.51 | peak | +39.7% |  | 1x |
| 2025-02-19 | RDDT | 225.23 (2025-02-07) | 86.91 (2025-04-04) | 61% | db | 2025-04-29, 122.14 | 27.2% | 2025-08-13, 234.77 | peak | +92.2% |  | 1x |
| 2025-02-19 | FUTU | 123.97 (2024-10-07) | 73.63 (2025-04-10) | 41% | third | 2025-04-30, 90.85 | 0.5% | 2025-07-08, 128.47 | peak | +41.4% |  | 1x |
| 2025-02-19 | CRDO | 85.50 (2025-01-22) | 33.30 (2025-04-04) | 61% | db | 2025-05-02, 48.26 | 27.8% | 2025-06-18, 85.59 | peak | +77.4% |  | 1x |
| 2025-02-19 | ANET | 129.82 (2025-01-22) | 64.37 (2025-04-04) | 50% | third | 2025-05-02, 91.02 | 5.3% | 2025-08-06, 138.78 | peak | +52.5% | yes | 2x |
| 2025-02-19 | NET | 176.50 (2025-02-13) | 97.08 (2025-04-04) | 45% | third | 2025-05-05, 124.64 | 0.9% | 2025-05-06, 122.29 | stop | -1.9% |  | 1x |
| 2025-02-19 | AFRM | 80.98 (2025-02-18) | 35.75 (2025-04-04) | 56% | third | 2025-05-05, 52.09 | 2.4% | 2025-05-09, 46.41 | stop | -10.9% | yes | 2x |
| 2025-02-19 | BS6.SI | 2.15 (2025-02-19) | 1.25 (2025-04-09) | 42% | third | 2025-05-08, 1.57 | 1.2% | 2025-05-23, 1.52 | stop | -3.1% | yes | 2x |
| 2025-02-19 | DDOG | 168.65 (2024-12-06) | 87.00 (2025-04-08) | 48% | db | 2025-05-08, 109.22 | 18.6% | 2025-11-06, 190.82 | peak | +74.7% |  | 1x |
| 2025-02-19 | IOT | 60.96 (2025-02-18) | 33.46 (2025-04-04) | 45% | third | 2025-05-09, 43.30 | 1.6% | 2025-06-10, 41.94 | stop | -3.1% |  | 1x |
| 2025-02-19 | ALAB | 145.81 (2024-12-26) | 52.94 (2025-04-04) | 64% | db | 2025-05-12, 80.28 | 32.2% | 2025-08-06, 174.39 | peak | +117.2% |  | 1x |
| 2025-02-19 | PDD | 157.57 (2024-05-24) | 88.35 (2025-04-10) | 44% | third | 2025-05-13, 119.45 | 6.7% | 2025-05-27, 102.98 | stop | -13.8% |  | 1x |
| 2025-02-19 | WTC.AX | 94.29 (2024-10-01) | 45.49 (2025-04-07) | 52% | third | 2025-05-13, 64.85 | 4.8% | 2025-09-03, 61.37 | stop | -5.4% |  | 1x |
| 2025-02-19 | 4568.T | 40.09 (2024-08-29) | 20.69 (2025-04-11) | 48% | db | 2025-05-27, 25.56 | 16.3% | 2025-07-07, 21.00 | stop | -17.8% |  | 1x |
| 2025-02-19 | LOTB.BR | 13433.67 (2024-10-17) | 8336.51 (2025-04-07) | 38% | third | 2025-05-28, 10219.22 | 1.8% | 2025-05-29, 9992.33 | stop | -2.2% |  | 1x |
| 2025-02-19 | UTHR | 410.00 (2024-11-08) | 278.89 (2025-04-10) | 32% | third | 2025-06-03, 324.20 | 0.5% | 2025-06-05, 319.71 | stop | -1.4% |  | 1x |
| 2025-02-19 | MDB | 451.52 (2024-02-23) | 145.85 (2025-04-08) | 68% | db | 2025-06-05, 225.38 | 32.7% | 2026-06-08, 352.56 | time | +56.4% |  | 1x |
| 2025-02-19 | LLY | 945.62 (2024-08-30) | 706.82 (2025-05-23) | 25% | third | 2025-06-11, 800.81 | 1.8% | 2025-06-17, 783.61 | stop | -2.1% |  | 1x |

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
| PLTR | 2024 | 2021-07-30 | 2023-05-31 | +1347% |
| CRDO | 2025 | 2025-03-31 | 2025-06-30 | +227% |
| ALAB | 2025 | 2025-01-31 | 2025-07-31 | +253% |
| MU | 2025 | 2010-07-30 | 2014-01-31 | +5301% |
| SNDK | 2026 | 2026-05-29 | 2026-05-29 | +38% |
| NOW | 2016 | 2015-08-31 | 2015-11-30 | +1245% |
| CRWD | 2020 | 2020-06-30 | 2020-06-30 | +1012% |
| DDOG | 2020 | 2020-07-31 | 2020-09-30 | +187% |
| AXON | 2021 | 2008-02-29 | 2012-11-30 | +10444% |
| FICO | 2021 | 2012-11-30 | 2016-07-29 | +1782% |
| APP | 2024 | 2023-11-30 | 2024-02-29 | +1128% |
| VRT | 2023 | 2023-10-31 | 2023-10-31 | +861% |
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
| ORLY | 2015 | 2009-11-30 | 2010-04-30 | +3209% |
| MA | 2015 | 2007-12-31 | 2007-12-31 | +3409% |
| ADBE | 2016 | 2007-12-31 | 2012-01-31 | +2124% |
| ISRG | 2018 | 2007-12-31 | 2007-12-31 | +1601% |
| MSFT | 2016 | 2007-12-31 | 2007-12-31 | +2091% |

## 6. Data coverage

- FMP symbols requested: 1350; with income statements: 1349; with ≥ 40 quarters (10y): 1216; median first quarter: 2004-03-31; median earnings rows: 72
- Tickers with usable quarters: 1349; median quarters per ticker: 73; earliest usable quarter overall: 1985-01-31

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
