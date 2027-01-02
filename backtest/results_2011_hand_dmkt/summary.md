# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-02 08:00 UTC · 181 month-ends 2011-12-30 → 2026-12-31 · 1261 tickers with prices · 1349 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 13359 | +0.4% | +1.2% | +2.7% | +6.6% | 48% | +19.8% | +1.3% |
| 2 | 13912 | +0.1% | +0.4% | +1.1% | +2.6% | 47% | +15.9% | -2.7% |
| 3 | 14015 | +0.2% | +0.4% | +0.7% | +2.1% | 48% | +15.4% | -3.3% |
| 4 | 14273 | +0.2% | +0.7% | +1.3% | +2.6% | 48% | +15.9% | -2.8% |
| 5 | 14341 | +0.3% | +0.7% | +1.4% | +3.5% | 50% | +16.8% | -1.8% |
| 6 | 14351 | +0.4% | +1.2% | +2.6% | +5.5% | 52% | +18.8% | +0.2% |
| 7 | 14231 | +0.4% | +1.1% | +2.6% | +6.0% | 53% | +19.3% | +0.7% |
| 8 | 14274 | +0.6% | +1.8% | +3.7% | +7.3% | 53% | +20.6% | +1.9% |
| 9 | 14054 | +0.6% | +1.6% | +3.7% | +7.9% | 54% | +21.3% | +2.6% |
| 10 | 13699 | +0.8% | +2.4% | +4.8% | +9.4% | 55% | +22.8% | +4.1% |

Top decile minus bottom decile, 12M excess return: **+2.8 pp**; rank correlation of decile vs 12M excess: **0.73**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 130202 | 13.4% | 3.3% | 4.8% |
| Score decile 10 | 12749 | 18.5% | 5.0% | 6.9% |
| Score decile 1 | 12341 | 16.4% | 4.9% | 6.0% |
| Score top quintile ∩ buy state | 9349 | 18.4% | 5.3% | 6.5% |
| Score top decile ∩ buy state | 4837 | 19.4% | 6.3% | 7.6% |
| Financials lane top decile ∩ buy state | 780 | 17.3% | 2.1% | 4.1% |
| Current gates proxy | 12435 | 17.5% | 5.6% | 8.0% |
| Inflection (buy state + accelerating growth) | 16001 | 16.6% | 4.6% | 5.7% |
| Score top quintile ∩ buy state OR Inflection | 20558 | 16.4% | 4.3% | 5.4% |
| Buy state, any score (all tickers) | 50479 | 13.9% | 3.6% | 4.7% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +10.7% / 59% (n=6955)
- 2020–22: +3.6% / 48% (n=2776)
- 2023–26: +11.7% / 51% (n=3018)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 67274 | +0.5% / +0.1% | 51% | +1.4% / +0.4% | 51% | +6.0% / +0.6% | 51% | +0.0% | +0.4% |
| Caution | 35236 | +0.3% / +0.1% | 51% | +0.7% / -0.1% | 50% | +3.4% / -0.8% | 49% | -0.0% | -1.2% |
| Ignition | 18 | +4.2% / +2.5% | 67% | +6.8% / -3.1% | 44% | +24.7% / +3.2% | 56% | +4.0% | +20.4% |
| Pullback-buy | 339 | +0.7% / -0.3% | 48% | +2.6% / +0.0% | 50% | +11.4% / +1.7% | 52% | +0.5% | +6.4% |
| Breakout | 6806 | +0.4% / -0.0% | 50% | +1.0% / -0.4% | 49% | +6.8% / +0.7% | 51% | +0.1% | +2.8% |
| Confirmed trend | 47582 | +0.4% / +0.0% | 50% | +1.2% / -0.1% | 50% | +5.9% / +0.3% | 50% | +0.1% | +2.0% |
| Base | 53396 | +0.1% / -0.1% | 49% | +0.4% / -0.3% | 49% | +2.0% / -1.0% | 48% | -0.2% | -1.9% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 7318 | +0.7% | +2.2% | +9.9% | 57% |
| Caution | 4459 | +0.5% | +2.1% | +8.2% | 54% |
| Pullback-buy | 71 | +3.2% | +3.0% | +13.4% | 61% |
| Breakout | 1229 | +0.6% | +1.3% | +9.5% | 53% |
| Confirmed trend | 8607 | +0.8% | +2.4% | +9.8% | 54% |
| Base | 6112 | +0.6% | +1.3% | +5.8% | 53% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2011-12-30 → 2026-11-30 (180 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +13.7% | +20.5% | 0.73 | -37.1% | 54% | 5 |
| Financials lane: top quintile ∩ Buy state | +14.0% | +17.9% | 0.83 | -35.7% | 60% | 10 |
| Score top decile | +22.3% | +17.7% | 1.23 | -36.2% | 68% | 76 |
| Score top quintile ∩ Buy state | +22.8% | +17.8% | 1.25 | -33.7% | 66% | 55 |
| Score top decile ∩ Buy state | +25.2% | +18.7% | 1.31 | -28.4% | 68% | 28 |
| Score top decile ∩ Confirmed trend | +26.5% | +19.1% | 1.34 | -26.8% | 68% | 24 |
| Buy state only (all tickers) | +17.7% | +14.3% | 1.22 | -20.5% | 71% | 303 |
| Inflection (buy state + accelerating growth) | +21.1% | +16.4% | 1.26 | -29.7% | 68% | 96 |
| Score top quintile ∩ Buy state OR Inflection | +20.5% | +15.9% | 1.26 | -29.7% | 67% | 122 |
| Current gates proxy (beat≥2Q, rev≥20%) | +25.6% | +17.8% | 1.38 | -24.2% | 67% | 77 |
| 12-1 momentum top decile (all) | +25.6% | +19.4% | 1.28 | -27.0% | 71% | 116 |
| Scored universe (equal weight) | +17.6% | +14.8% | 1.18 | -26.2% | 70% | 776 |
| All tickers (equal weight) | +16.6% | +14.7% | 1.12 | -24.6% | 68% | 1163 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +24.4% | +18.1% | 1.31 | -23.6% | 64% | 28 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +25.1% | +18.4% | 1.32 | -23.5% | 64% | 24 |
| Score top decile + NDX storm-warning regime | +22.0% | +15.9% | 1.33 | -20.5% | 65% | 76 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +21.1% | +15.4% | 1.33 | -19.0% | 64% | 96 |
| Scored universe (equal weight) + NDX storm-warning regime | +17.4% | +13.2% | 1.28 | -18.2% | 67% | 776 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +24.7% | +18.3% | 1.30 | -21.3% | 64% | 28 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +25.3% | +18.6% | 1.32 | -21.3% | 64% | 24 |
| Score top decile + NDX storm-warning, all-or-nothing | +22.3% | +16.1% | 1.34 | -19.9% | 65% | 76 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +21.1% | +15.6% | 1.31 | -20.3% | 64% | 96 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +17.4% | +13.5% | 1.26 | -22.7% | 67% | 776 |
| S&P 500 | +12.4% | +13.9% | 0.91 | -24.8% | 66% |  |
| S&P 500 + NDX storm-warning regime | +12.3% | +12.5% | 0.99 | -19.1% | 63% |  |
| MSCI ACWI (ETF) | +10.9% | +13.6% | 0.83 | -25.7% | 66% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **1758** across 903 tickers (1391 episodes in names with fundamentals). Median gain 172%, median length 596 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 1758 | 94% | **80%** | 48% | 49% |
| Technical buy state (any) | with fundamentals | 1391 | 96% | **80%** | 49% | 49% |
| Score top quintile | with fundamentals | 1391 | 50% | **40%** | 33% |  |
| Score top quintile ∩ buy state | with fundamentals | 1391 | 44% | **31%** | 18% | 35% |
| Current gates proxy | with fundamentals | 1391 | 36% | **24%** | 17% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 1391 | 77% | **56%** | 30% | 39% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 1391 | 80% | **60%** | 33% | 42% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=1707): median drawdown from peak when the state first turned Caution/Exit **-19%**; median worst drawdown in the 12 months after the peak -39%; episodes with no Caution/Exit within the sample: 3%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2011 | 1 | 0% | 100% | 100% | 100% |
| 2012 | 119 | 33% | 50% | 55% | 90% |
| 2013 | 39 | 44% | 41% | 51% | 90% |
| 2014 | 18 | 39% | 44% | 61% | 94% |
| 2015 | 26 | 50% | 81% | 88% | 96% |
| 2016 | 102 | 30% | 66% | 69% | 87% |
| 2017 | 37 | 46% | 70% | 76% | 86% |
| 2018 | 31 | 68% | 90% | 94% | 100% |
| 2019 | 66 | 53% | 65% | 74% | 88% |
| 2020 | 448 | 17% | 45% | 48% | 70% |
| 2021 | 10 | 10% | 40% | 40% | 50% |
| 2022 | 141 | 49% | 66% | 70% | 79% |
| 2023 | 92 | 38% | 67% | 72% | 89% |
| 2024 | 104 | 39% | 72% | 80% | 91% |
| 2025 | 137 | 15% | 52% | 55% | 85% |
| 2026 | 20 | 0% | 0% | 0% | 5% |

**The 25 largest episodes (names with fundamentals):**

| Ticker | Start | Peak | Gain | Score+state flag | Captured | Inflection flag | Captured | Union caught | Exit drawdown |
|---|---|---|---:|---|---:|---|---:|---|---:|
| 5803.T | 2020-03-12 | 2026-05-13 | +12901% | 2025-02-28 | 5% | 2021-08-31 | 44% | yes | -40% |
| 267260.KS | 2019-09-27 | 2026-05-07 | +12843% | 2024-01-31 | 9% | 2022-07-29 | 37% | yes | -28% |
| 298040.KS | 2022-07-13 | 2026-05-07 | +8326% | 2025-02-28 | 12% | 2023-05-31 | 64% | yes | -47% |
| SHOP.TO | 2016-01-13 | 2021-11-19 | +7789% | 2017-01-31 | 42% | 2016-07-29 | 63% | yes | -20% |
| SMCI | 2020-03-18 | 2024-03-13 | +7335% | 2022-08-31 | 24% | 2021-02-26 | 48% | yes | -34% |
| FIX | 2020-03-16 | 2026-06-22 | +6683% | 2021-01-29 | 56% | 2021-01-29 | 56% | yes | -25% |
| SNDK | 2025-02-13 | 2026-06-25 | +6386% | 2026-05-29 | 1% | 2026-01-30 | 5% | yes | -48% |
| 285A.T | 2024-12-18 | 2026-06-22 | +6359% | 2026-05-29 | 1% | 2026-02-27 | 6% | yes | -57% |
| DIM.PA | 2012-03-22 | 2021-09-10 | +5991% | 2013-07-31 | 43% | 2015-10-30 | 17% | yes | -16% |
| VIPS | 2012-03-23 | 2015-04-10 | +5355% | 2013-03-29 | 17% | 2013-03-29 | 17% | yes | -26% |
| 402340.KS | 2023-03-15 | 2026-06-22 | +4614% | 2024-05-31 | 47% | 2024-05-31 | 47% | yes | -43% |
| CLS.TO | 2022-08-26 | 2026-06-02 | +4284% | 2025-07-31 | 3% | 2024-04-30 | 23% | yes | -30% |
| VRT | 2022-06-13 | 2026-05-14 | +3915% | 2023-10-31 | 22% | 2023-04-28 | 62% | yes | -36% |
| APP | 2022-09-21 | 2025-12-22 | +3370% | 2024-02-29 | 33% | 2023-07-31 | 66% | yes | -36% |
| CVNA | 2017-04-28 | 2021-08-10 | +3234% | – |  | 2018-04-30 | 41% | yes | -18% |
| SE | 2018-03-14 | 2021-10-19 | +3191% | 2019-08-30 | 33% | 2019-02-28 | 50% | yes | -22% |
| 000660.KS | 2023-03-15 | 2026-06-22 | +3132% | 2025-06-30 | 25% | 2023-10-31 | 69% | yes | -37% |
| CRDO | 2022-05-10 | 2026-06-22 | +3111% | 2025-06-30 | 7% | 2023-01-31 | 53% | yes | -32% |
| 196170.KQ | 2017-03-08 | 2020-09-02 | +3022% | 2020-02-28 | 14% | 2017-10-31 | 78% | yes | -36% |
| RKLB | 2023-10-11 | 2026-05-27 | +3010% | 2025-12-31 | 4% | 2024-09-30 | 48% | yes | -32% |
| NEM.DE | 2012-07-26 | 2020-06-03 | +2906% | 2012-12-31 | 78% | – |  | yes | 1% |
| 000150.KS | 2022-09-28 | 2026-06-01 | +2799% | – |  | 2025-07-31 | 9% | yes | -34% |
| 010120.KS | 2022-08-05 | 2026-05-07 | +2716% | – |  | 2023-04-28 | 88% | yes | -41% |
| 2382.HK | 2013-11-08 | 2018-06-12 | +2650% | 2014-06-30 | 57% | 2014-06-30 | 57% | yes | -25% |
| LONN.SW | 2012-05-22 | 2021-09-06 | +2599% | 2014-08-29 | 29% | 2012-12-31 | 71% | yes | -21% |
| LITE | 2023-11-27 | 2026-10-06 | +2535% | 2026-09-30 | 1% | 2024-07-31 | 82% | yes | -26% |
| SRT3.DE | 2014-08-20 | 2021-09-08 | +2500% | 2016-02-29 | 40% | 2015-06-30 | 57% | yes | -24% |
| BE | 2023-12-11 | 2026-06-22 | +2460% | 2025-10-31 | 7% | 2025-10-31 | 7% | yes | -40% |
| BAMI.MI | 2020-03-12 | 2026-08-06 | +2370% | – |  | 2021-05-31 | 31% | yes | -23% |
| 5801.T | 2023-11-23 | 2026-05-26 | +2367% | – |  | – |  | no | -48% |

## 7. Daily cadence — buy the day the confirmation prints (vs acting at month-ends)

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.


**Universe: core list + fintech add-on** (financials-lane names in the pooled growth top 5% with quality above the bottom quarter join the list; exclusions kept).

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +23.0% | -38.7% | 2026-11-23 | 1.23 | 1984 | 38% | +7.5% | -2.4% | 7% | 0% | 58 / 98 | 35.6 | 62 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +22.5% | -36.3% | 2026-11-23 | 1.25 | 1984 | 38% | +7.5% | -2.4% | 7% | 0% | 58 / 98 | 35.6 | 62 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.7% | -29.4% | 2026-11-23 | 1.31 | 1767 | 40% | +8.0% | -2.2% | 7% | 0% | 75 / 106 | 34.2 | 62 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +24.6% | -30.9% | 2026-11-20 | 1.29 | 1210 | 43% | +11.4% | -2.5% | 10% | 0% | 104 / 146 | 32.3 | 62 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +24.0% | -28.2% | 2026-11-20 | 1.31 | 1210 | 43% | +11.4% | -2.5% | 10% | 0% | 104 / 146 | 32.3 | 62 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.1% | -26.6% | 2018-12-24 | 1.28 | 1110 | 43% | +9.8% | -2.8% | 9% | 0% | 106 / 147 | 29.7 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +25.4% | -30.1% | 2026-11-20 | 1.29 | 1011 | 47% | +14.2% | -1.4% | 11% | 1% | 128 / 173 | 32.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +24.5% | -28.4% | 2018-12-24 | 1.32 | 1011 | 47% | +14.2% | -1.4% | 11% | 1% | 128 / 173 | 32.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +24.6% | -28.5% | 2018-12-24 | 1.32 | 1011 | 48% | +14.0% | -1.2% | 11% | 1% | 128 / 173 | 32.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.7% | -28.6% | 2018-12-24 | 1.24 | 972 | 46% | +11.1% | -1.8% | 10% | 1% | 122 / 165 | 29.3 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +23.9% | -29.2% | 2018-12-24 | 1.35 | 1200 | 47% | +13.9% | -1.3% | 11% | 1% | 130 / 176 | 38.7 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +23.9% | -29.2% | 2018-12-24 | 1.36 | 1257 | 47% | +13.7% | -1.2% | 11% | 1% | 132 / 177 | 40.8 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +23.0% | -25.2% | 2018-12-24 | 1.34 | 980 | 49% | +25.9% | -0.8% | 15% | 4% | 186 / 321 | 57.6 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +23.4% | -26.3% | 2026-11-20 | 1.33 | 929 | 47% | +22.0% | -1.2% | 14% | 4% | 164 / 279 | 47.4 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +25.6% | -28.1% | 2018-12-24 | 1.35 | 1006 | 47% | +15.7% | -1.2% | 11% | 2% | 135 / 189 | 34.8 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +25.5% | -29.5% | 2018-12-24 | 1.36 | 1011 | 47% | +15.8% | -1.2% | 12% | 2% | 134 / 186 | 34.3 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +26.3% | -28.5% | 2018-12-24 | 1.39 | 1022 | 47% | +17.0% | -1.4% | 12% | 2% | 134 / 186 | 34.9 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.2% | -28.1% | 2018-12-24 | 1.33 | 1011 | 47% | +14.2% | -1.4% | 11% | 1% | 128 / 173 | 32.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.7% | -30.4% | 2019-03-04 | 1.25 | 1011 | 47% | +14.2% | -1.4% | 11% | 1% | 128 / 173 | 32.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.2% | -30.5% | 2022-05-09 | 1.32 | 1011 | 47% | +14.2% | -1.4% | 11% | 1% | 128 / 173 | 32.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +26.2% | -35.3% | 2022-05-09 | 1.25 | 1011 | 47% | +14.2% | -1.4% | 11% | 1% | 128 / 173 | 32.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +20.4% | -27.5% | 2018-12-24 | 1.22 | 1046 | 49% | +9.2% | -0.5% | 9% | 1% | 102 / 149 | 28.5 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +22.7% | -27.3% | 2018-12-24 | 1.28 | 1026 | 47% | +11.8% | -1.3% | 11% | 1% | 118 / 165 | 31.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +25.0% | -27.3% | 2018-12-24 | 1.33 | 853 | 45% | +13.7% | -2.6% | 10% | 1% | 114 / 163 | 25.5 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +23.7% | -28.4% | 2018-12-24 | 1.31 | 986 | 47% | +13.8% | -1.3% | 11% | 1% | 128 / 173 | 31.2 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +24.6% | -28.5% | 2023-02-24 | 1.34 | 888 | 46% | +14.6% | -1.9% | 11% | 1% | 127 / 173 | 28.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +24.0% | -29.9% | 2018-12-24 | 1.33 | 799 | 45% | +14.5% | -1.9% | 12% | 1% | 125 / 172 | 25.1 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +21.6% | -29.3% | 2023-10-27 | 1.21 | 649 | 46% | +13.1% | -1.6% | 10% | 1% | 125 / 171 | 20.3 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +27.8% | -27.1% | 2018-12-24 | 1.46 | 1200 | 48% | +16.4% | -0.8% | 12% | 1% | 126 / 169 | 37.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +27.9% | -27.2% | 2018-12-24 | 1.46 | 1200 | 49% | +16.0% | -1.0% | 12% | 1% | 126 / 169 | 37.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +20.0% | -24.4% | 2023-10-27 | 1.24 | 1011 | 47% | +14.2% | -1.4% | 11% | 1% | 128 / 173 | 32.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +21.6% | -24.5% | 2023-02-21 | 1.29 | 1011 | 47% | +14.2% | -1.4% | 11% | 1% | 128 / 173 | 32.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +20.5% | -26.2% | 2022-02-18 | 1.26 | 1011 | 47% | +14.2% | -1.4% | 11% | 1% | 128 / 173 | 32.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +20.8% | -26.1% | 2019-01-16 | 1.25 | 1011 | 47% | +14.2% | -1.4% | 11% | 1% | 128 / 173 | 32.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +30.6% | -31.2% | 2023-10-27 | 1.40 | 1011 | 47% | +14.2% | -1.4% | 11% | 1% | 128 / 173 | 32.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +25.9% | -28.4% | 2018-12-24 | 1.32 | 1011 | 47% | +14.2% | -1.4% | 11% | 1% | 128 / 173 | 32.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +25.7% | -28.4% | 2018-12-24 | 1.32 | 1011 | 47% | +14.2% | -1.4% | 11% | 1% | 128 / 173 | 32.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +24.3% | -28.4% | 2018-12-24 | 1.32 | 1156 | 46% | +14.6% | -1.6% | 11% | 1% | 115 / 163 | 33.7 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +25.2% | -28.4% | 2018-12-24 | 1.35 | 1156 | 46% | +14.6% | -1.6% | 11% | 1% | 115 / 163 | 33.7 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +29.4% | -28.4% | 2018-12-24 | 1.46 | 1156 | 46% | +14.6% | -1.6% | 11% | 1% | 115 / 163 | 33.7 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +26.2% | -28.4% | 2018-12-24 | 1.38 | 1156 | 46% | +14.6% | -1.6% | 11% | 1% | 115 / 163 | 33.7 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +30.3% | -28.4% | 2018-12-24 | 1.47 | 1156 | 46% | +14.6% | -1.6% | 11% | 1% | 115 / 163 | 33.7 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +30.5% | -28.4% | 2018-12-24 | 1.48 | 1156 | 46% | +14.6% | -1.6% | 11% | 1% | 115 / 163 | 33.7 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +25.4% | -28.4% | 2018-12-24 | 1.35 | 1180 | 47% | +14.4% | -1.2% | 11% | 1% | 106 / 154 | 32.9 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +29.4% | -28.9% | 2020-04-03 | 1.46 | 1180 | 47% | +14.4% | -1.2% | 11% | 1% | 106 / 154 | 32.9 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +30.3% | -30.2% | 2020-04-03 | 1.47 | 1180 | 47% | +14.4% | -1.2% | 11% | 1% | 106 / 154 | 32.9 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +30.7% | -29.8% | 2020-04-03 | 1.48 | 1180 | 47% | +14.4% | -1.2% | 11% | 1% | 106 / 154 | 32.9 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +24.5% | -28.6% | 2023-03-13 | 1.29 | 1040 | 45% | +13.8% | -1.9% | 11% | 1% | 129 / 174 | 32.3 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +30.9% | -28.6% | 2023-03-13 | 1.45 | 1040 | 45% | +13.8% | -1.9% | 11% | 1% | 129 / 174 | 32.3 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +30.9% | -28.4% | 2018-12-24 | 1.48 | 1011 | 47% | +14.2% | -1.4% | 11% | 1% | 128 / 173 | 32.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +24.2% | -31.2% | 2023-10-27 | 1.24 | 1011 | 47% | +14.2% | -1.4% | 11% | 1% | 128 / 173 | 32.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +25.7% | -32.7% | 2023-10-27 | 1.29 | 1011 | 47% | +14.2% | -1.4% | 11% | 1% | 128 / 173 | 32.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +24.1% | -30.3% | 2023-02-24 | 1.29 | 1011 | 47% | +14.2% | -1.4% | 11% | 1% | 128 / 173 | 32.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +24.2% | -31.2% | 2023-10-27 | 1.24 | 1011 | 47% | +14.2% | -1.4% | 11% | 1% | 128 / 173 | 32.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +25.6% | -31.2% | 2023-10-27 | 1.29 | 1011 | 47% | +14.2% | -1.4% | 11% | 1% | 128 / 173 | 32.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +24.5% | -30.9% | 2023-10-27 | 1.27 | 1011 | 47% | +14.2% | -1.4% | 11% | 1% | 128 / 173 | 32.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +30.9% | -30.9% | 2023-10-27 | 1.43 | 1011 | 47% | +14.2% | -1.4% | 11% | 1% | 128 / 173 | 32.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +32.5% | -32.4% | 2023-10-27 | 1.48 | 1011 | 47% | +14.2% | -1.4% | 11% | 1% | 128 / 173 | 32.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +30.9% | -28.4% | 2018-12-24 | 1.48 | 1011 | 47% | +14.2% | -1.4% | 11% | 1% | 128 / 173 | 32.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +30.9% | -30.9% | 2023-10-27 | 1.43 | 1011 | 47% | +14.2% | -1.4% | 11% | 1% | 128 / 173 | 32.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +32.4% | -30.9% | 2023-10-27 | 1.47 | 1011 | 47% | +14.2% | -1.4% | 11% | 1% | 128 / 173 | 32.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +28.9% | -30.9% | 2023-10-27 | 1.40 | 1011 | 47% | +14.2% | -1.4% | 11% | 1% | 128 / 173 | 32.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +30.5% | -30.9% | 2023-10-27 | 1.44 | 1011 | 47% | +14.2% | -1.4% | 11% | 1% | 128 / 173 | 32.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +31.3% | -30.9% | 2023-10-27 | 1.46 | 1011 | 47% | +14.2% | -1.4% | 11% | 1% | 128 / 173 | 32.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +31.8% | -30.9% | 2023-10-27 | 1.47 | 1011 | 47% | +14.2% | -1.4% | 11% | 1% | 128 / 173 | 32.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm, 2x in V windows | +34.3% | -27.1% | 2018-12-24 | 1.60 | 1200 | 48% | +16.4% | -0.8% | 12% | 1% | 126 / 169 | 37.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +35.8% | -30.9% | 2023-10-27 | 1.59 | 1200 | 48% | +16.4% | -0.8% | 12% | 1% | 126 / 169 | 37.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed [executed one close later] | +35.1% | -31.9% | 2023-10-27 | 1.57 | 1200 | 49% | +16.0% | -1.0% | 12% | 1% | 126 / 169 | 37.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm, 2x in V windows | +34.5% | -27.1% | 2018-12-24 | 1.60 | 1203 | 48% | +17.2% | -0.9% | 12% | 1% | 126 / 170 | 37.3 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +36.0% | -30.8% | 2023-10-27 | 1.59 | 1203 | 48% | +17.2% | -0.9% | 12% | 1% | 126 / 170 | 37.3 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm, 2x in V windows | +34.2% | -28.4% | 2018-12-24 | 1.57 | 1169 | 48% | +17.4% | -1.0% | 12% | 1% | 132 / 178 | 38.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +35.7% | -30.8% | 2023-10-27 | 1.56 | 1169 | 48% | +17.4% | -1.0% | 12% | 1% | 132 / 178 | 38.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm, 2x in V windows | +33.7% | -29.7% | 2026-11-20 | 1.55 | 1198 | 47% | +17.2% | -1.3% | 12% | 1% | 129 / 176 | 38.5 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +35.1% | -30.8% | 2023-10-27 | 1.54 | 1198 | 47% | +17.2% | -1.3% | 12% | 1% | 129 / 176 | 38.5 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +33.0% | -30.9% | 2023-10-27 | 1.55 | 1200 | 48% | +16.4% | -0.8% | 12% | 1% | 126 / 169 | 37.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book [executed one close later] | +32.6% | -31.9% | 2023-10-27 | 1.53 | 1200 | 49% | +16.0% | -1.0% | 12% | 1% | 126 / 169 | 37.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +34.2% | -30.9% | 2023-10-27 | 1.57 | 1200 | 48% | +16.4% | -0.8% | 12% | 1% | 126 / 169 | 37.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book [executed one close later] | +33.7% | -31.9% | 2023-10-27 | 1.55 | 1200 | 49% | +16.0% | -1.0% | 12% | 1% | 126 / 169 | 37.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +34.9% | -30.9% | 2023-10-27 | 1.58 | 1200 | 48% | +16.4% | -0.8% | 12% | 1% | 126 / 169 | 37.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book [executed one close later] | +34.5% | -31.9% | 2023-10-27 | 1.57 | 1200 | 49% | +16.0% | -1.0% | 12% | 1% | 126 / 169 | 37.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +35.3% | -30.9% | 2023-10-27 | 1.59 | 1200 | 48% | +16.4% | -0.8% | 12% | 1% | 126 / 169 | 37.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +35.0% | -31.9% | 2023-10-27 | 1.58 | 1200 | 49% | +16.0% | -1.0% | 12% | 1% | 126 / 169 | 37.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +25.2% | -32.6% | 2026-11-20 | 1.28 | 1149 | 48% | +14.8% | -0.6% | 11% | 1% | 132 / 176 | 36.9 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +24.4% | -29.3% | 2018-12-24 | 1.32 | 1149 | 48% | +14.8% | -0.6% | 11% | 1% | 132 / 176 | 36.9 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -27.7% | 2018-12-24 | 1.30 | 1160 | 48% | +12.4% | -1.0% | 10% | 1% | 123 / 165 | 35.0 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +26.1% | -34.8% | 2022-05-09 | 1.26 | 1149 | 48% | +14.8% | -0.6% | 11% | 1% | 132 / 176 | 36.9 | 62 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +31.9% | -29.3% | 2018-12-24 | 1.47 | 1149 | 48% | +14.8% | -0.6% | 11% | 1% | 132 / 176 | 36.9 | 62 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.5% | -36.2% | 2026-12-15 | 1.22 | 905 | 45% | +12.2% | -2.6% | 10% | 1% | 120 / 163 | 26.9 | 62 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.0% | -32.9% | 2026-11-20 | 1.25 | 905 | 45% | +12.2% | -2.6% | 10% | 1% | 120 / 163 | 26.9 | 62 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.0% | -31.4% | 2026-12-17 | 1.29 | 850 | 46% | +11.7% | -1.5% | 10% | 1% | 118 / 161 | 25.1 | 62 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +25.9% | -29.1% | 2026-11-20 | 1.31 | 1000 | 51% | +16.9% | +0.6% | 12% | 1% | 153 / 198 | 36.2 | 62 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +25.5% | -26.7% | 2018-12-24 | 1.35 | 1000 | 51% | +16.9% | +0.6% | 12% | 1% | 153 / 198 | 36.2 | 62 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +24.9% | -28.6% | 2018-12-24 | 1.31 | 1017 | 50% | +15.0% | +0.0% | 12% | 1% | 151 / 185 | 34.3 | 62 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +22.6% | -26.7% | 2018-12-24 | 1.33 | 1000 | 51% | +16.9% | +0.6% | 12% | 1% | 153 / 198 | 36.2 | 62 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.5% | -27.9% | 2019-02-13 | 1.21 | 1000 | 51% | +16.9% | +0.6% | 12% | 1% | 153 / 198 | 36.2 | 62 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +23.4% | -30.1% | 2022-05-09 | 1.31 | 1000 | 51% | +16.9% | +0.6% | 12% | 1% | 153 / 198 | 36.2 | 62 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +27.2% | -33.6% | 2022-05-09 | 1.28 | 1000 | 51% | +16.9% | +0.6% | 12% | 1% | 153 / 198 | 36.2 | 62 |
| Db8x4.Q75x50.Dn30x5 | daily | Caution/Exit | drift | storm | +30.4% | -36.0% | 2026-11-23 | 1.29 | 983 | 38% | +8.7% | -2.8% | 8% | 0% | 54 / 95 | 17.0 | 28 |
| Db8x4.Q75x50.Dn30x5 | daily | Caution/Exit | monthly EW | storm | +29.3% | -33.6% | 2026-11-23 | 1.29 | 983 | 38% | +8.7% | -2.8% | 8% | 0% | 54 / 95 | 17.0 | 28 |
| Db8x4.Q75x50.Dn30x5 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +30.1% | -31.4% | 2026-11-25 | 1.32 | 849 | 40% | +9.5% | -2.3% | 8% | 0% | 75 / 104 | 16.1 | 28 |
| Db8x4.Q75x50.Dn30x5 | daily, 3-day confirmation | Caution/Exit | drift | storm | +33.8% | -33.0% | 2023-02-22 | 1.40 | 575 | 46% | +15.1% | -1.6% | 12% | 1% | 99 / 142 | 15.0 | 28 |
| Db8x4.Q75x50.Dn30x5 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +32.9% | -32.1% | 2023-02-22 | 1.42 | 575 | 46% | +15.1% | -1.6% | 12% | 1% | 99 / 142 | 15.0 | 28 |
| Db8x4.Q75x50.Dn30x5 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +30.4% | -30.5% | 2023-02-24 | 1.33 | 511 | 45% | +12.0% | -2.2% | 11% | 0% | 100 / 142 | 13.3 | 28 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | drift | storm | +33.6% | -30.9% | 2023-02-22 | 1.38 | 473 | 49% | +18.8% | -0.3% | 14% | 2% | 133 / 174 | 15.0 | 28 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +32.8% | -29.8% | 2023-02-22 | 1.42 | 473 | 49% | +18.8% | -0.3% | 14% | 2% | 133 / 174 | 15.0 | 28 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +32.6% | -30.5% | 2023-02-22 | 1.41 | 473 | 49% | +18.8% | -0.6% | 14% | 2% | 133 / 174 | 15.0 | 28 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +30.8% | -29.3% | 2023-02-24 | 1.34 | 445 | 47% | +14.4% | -1.7% | 12% | 1% | 126 / 162 | 13.2 | 28 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +29.2% | -29.8% | 2023-02-22 | 1.40 | 473 | 49% | +18.8% | -0.3% | 14% | 2% | 133 / 174 | 15.0 | 28 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +25.4% | -32.8% | 2019-03-04 | 1.29 | 473 | 49% | +18.8% | -0.3% | 14% | 2% | 133 / 174 | 15.0 | 28 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +31.4% | -31.1% | 2022-02-22 | 1.44 | 473 | 49% | +18.8% | -0.3% | 14% | 2% | 133 / 174 | 15.0 | 28 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +36.4% | -35.0% | 2020-03-23 | 1.42 | 473 | 49% | +18.8% | -0.3% | 14% | 2% | 133 / 174 | 15.0 | 28 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +36.1% | -26.7% | 2025-04-07 | 1.55 | 670 | 50% | +21.5% | +0.3% | 15% | 1% | 132 / 168 | 20.6 | 28 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +36.4% | -28.2% | 2025-04-07 | 1.56 | 670 | 51% | +21.0% | +0.5% | 15% | 1% | 132 / 168 | 20.6 | 28 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +45.0% | -30.1% | 2023-10-26 | 1.66 | 670 | 50% | +21.5% | +0.3% | 15% | 1% | 132 / 168 | 20.6 | 28 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +44.6% | -29.7% | 2023-10-26 | 1.65 | 670 | 51% | +21.0% | +0.5% | 15% | 1% | 132 / 168 | 20.6 | 28 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +32.9% | -28.7% | 2018-12-24 | 1.37 | 566 | 48% | +18.8% | -1.0% | 14% | 2% | 133 / 176 | 18.2 | 28 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +31.5% | -28.1% | 2018-12-24 | 1.39 | 566 | 48% | +18.8% | -1.0% | 14% | 2% | 133 / 176 | 18.2 | 28 |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +30.8% | -27.9% | 2023-03-13 | 1.36 | 572 | 48% | +15.4% | -1.0% | 13% | 1% | 124 / 162 | 16.9 | 28 |
| Db8x4.Q75x50.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +31.2% | -31.9% | 2023-02-24 | 1.23 | 447 | 47% | +16.2% | -1.7% | 11% | 1% | 117 / 158 | 13.0 | 28 |
| Db8x4.Q75x50.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +30.1% | -31.1% | 2023-02-24 | 1.24 | 447 | 47% | +16.2% | -1.7% | 11% | 1% | 117 / 158 | 13.0 | 28 |
| Db8x4.Q75x50.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +30.1% | -31.6% | 2016-04-05 | 1.21 | 419 | 48% | +14.4% | -0.7% | 12% | 1% | 117 / 156 | 12.0 | 28 |
| Db8x4.Q75x50.Dn30x5 | month-end | Caution/Exit | drift | storm | +33.7% | -29.5% | 2023-03-13 | 1.38 | 490 | 52% | +22.8% | +1.0% | 15% | 2% | 153 / 201 | 18.0 | 28 |
| Db8x4.Q75x50.Dn30x5 | month-end | Caution/Exit | monthly EW | storm | +32.2% | -28.4% | 2023-03-13 | 1.40 | 490 | 52% | +22.8% | +1.0% | 15% | 2% | 153 / 201 | 18.0 | 28 |
| Db8x4.Q75x50.Dn30x5 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +32.5% | -31.5% | 2023-03-13 | 1.36 | 501 | 50% | +20.0% | +0.4% | 15% | 1% | 149 / 183 | 16.7 | 28 |
| Db8x4.Q75x50.Dn30x5 | month-end | Caution/Exit | monthly EW | storm + trend half | +28.4% | -27.8% | 2018-12-24 | 1.37 | 490 | 52% | +22.8% | +1.0% | 15% | 2% | 153 / 201 | 18.0 | 28 |
| Db8x4.Q75x50.Dn30x5 | month-end | Caution/Exit | monthly EW | storm + trend out | +24.5% | -30.9% | 2019-02-13 | 1.24 | 490 | 52% | +22.8% | +1.0% | 15% | 2% | 153 / 201 | 18.0 | 28 |
| Db8x4.Q75x50.Dn30x5 | month-end | Caution/Exit | monthly EW | trend half | +30.0% | -30.1% | 2022-06-13 | 1.38 | 490 | 52% | +22.8% | +1.0% | 15% | 2% | 153 / 201 | 18.0 | 28 |
| Db8x4.Q75x50.Dn30x5 | month-end | Caution/Exit | monthly EW | none | +34.9% | -34.3% | 2020-03-18 | 1.37 | 490 | 52% | +22.8% | +1.0% | 15% | 2% | 153 / 201 | 18.0 | 28 |
| Db8x4.Q75x50.Dn30x3 | daily | Caution/Exit | drift | storm | +29.5% | -38.2% | 2026-11-25 | 1.24 | 974 | 37% | +8.2% | -2.8% | 7% | 0% | 52 / 93 | 16.5 | 27 |
| Db8x4.Q75x50.Dn30x3 | daily | Caution/Exit | monthly EW | storm | +28.4% | -36.0% | 2026-11-25 | 1.24 | 974 | 37% | +8.2% | -2.8% | 7% | 0% | 52 / 93 | 16.5 | 27 |
| Db8x4.Q75x50.Dn30x3 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +29.1% | -33.0% | 2026-11-25 | 1.26 | 838 | 39% | +9.1% | -2.3% | 8% | 0% | 70 / 102 | 15.6 | 27 |
| Db8x4.Q75x50.Dn30x3 | daily, 3-day confirmation | Caution/Exit | drift | storm | +33.5% | -31.7% | 2023-02-22 | 1.36 | 566 | 45% | +14.9% | -2.3% | 12% | 1% | 98 / 141 | 14.6 | 27 |
| Db8x4.Q75x50.Dn30x3 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +32.5% | -30.8% | 2023-02-21 | 1.38 | 566 | 45% | +14.9% | -2.3% | 12% | 1% | 98 / 141 | 14.6 | 27 |
| Db8x4.Q75x50.Dn30x3 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +29.9% | -29.2% | 2023-02-21 | 1.29 | 502 | 45% | +11.8% | -2.3% | 11% | 0% | 99 / 141 | 13.0 | 27 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | Caution/Exit | drift | storm | +33.6% | -30.1% | 2023-02-22 | 1.36 | 464 | 49% | +18.7% | -0.8% | 14% | 2% | 132 / 173 | 14.7 | 27 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +32.7% | -29.1% | 2023-02-22 | 1.40 | 464 | 49% | +18.7% | -0.8% | 14% | 2% | 132 / 173 | 14.7 | 27 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +32.6% | -29.5% | 2023-02-22 | 1.40 | 464 | 49% | +18.8% | -0.9% | 14% | 2% | 132 / 173 | 14.7 | 27 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +30.8% | -27.9% | 2023-02-24 | 1.32 | 435 | 47% | +14.3% | -1.7% | 12% | 0% | 126 / 162 | 12.9 | 27 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +29.2% | -29.1% | 2023-02-22 | 1.38 | 464 | 49% | +18.7% | -0.8% | 14% | 2% | 132 / 173 | 14.7 | 27 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +25.5% | -32.8% | 2019-03-04 | 1.27 | 464 | 49% | +18.7% | -0.8% | 14% | 2% | 132 / 173 | 14.7 | 27 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +31.1% | -30.1% | 2022-02-22 | 1.40 | 464 | 49% | +18.7% | -0.8% | 14% | 2% | 132 / 173 | 14.7 | 27 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +36.1% | -35.0% | 2020-03-23 | 1.39 | 464 | 49% | +18.7% | -0.8% | 14% | 2% | 132 / 173 | 14.7 | 27 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +35.9% | -27.1% | 2025-04-07 | 1.53 | 658 | 50% | +21.5% | +0.1% | 15% | 1% | 131 / 168 | 20.3 | 27 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +36.2% | -28.5% | 2025-04-07 | 1.54 | 658 | 50% | +21.0% | +0.1% | 15% | 1% | 131 / 168 | 20.3 | 27 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +44.8% | -30.2% | 2023-10-26 | 1.65 | 658 | 50% | +21.5% | +0.1% | 15% | 1% | 131 / 168 | 20.3 | 27 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +44.7% | -29.7% | 2023-10-26 | 1.64 | 658 | 50% | +21.0% | +0.1% | 15% | 1% | 131 / 168 | 20.3 | 27 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +32.4% | -30.0% | 2026-11-20 | 1.33 | 557 | 48% | +18.2% | -1.4% | 14% | 2% | 131 / 175 | 17.8 | 27 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +31.0% | -28.1% | 2018-12-24 | 1.35 | 557 | 48% | +18.2% | -1.4% | 14% | 2% | 131 / 175 | 17.8 | 27 |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +29.9% | -27.8% | 2023-03-13 | 1.32 | 563 | 48% | +14.9% | -1.2% | 13% | 1% | 122 / 161 | 16.5 | 27 |
| Db8x4.Q75x50.Dn30x3 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +30.5% | -33.3% | 2023-05-02 | 1.19 | 437 | 46% | +15.5% | -2.2% | 11% | 1% | 113 / 157 | 12.7 | 27 |
| Db8x4.Q75x50.Dn30x3 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +29.3% | -32.5% | 2023-05-02 | 1.19 | 437 | 46% | +15.5% | -2.2% | 11% | 1% | 113 / 157 | 12.7 | 27 |
| Db8x4.Q75x50.Dn30x3 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +29.1% | -32.4% | 2023-05-02 | 1.16 | 408 | 48% | +13.9% | -0.9% | 12% | 1% | 113 / 155 | 11.7 | 27 |
| Db8x4.Q75x50.Dn30x3 | month-end | Caution/Exit | drift | storm | +33.0% | -29.9% | 2023-03-13 | 1.34 | 482 | 52% | +22.1% | +0.7% | 15% | 1% | 153 / 199 | 17.5 | 27 |
| Db8x4.Q75x50.Dn30x3 | month-end | Caution/Exit | monthly EW | storm | +31.5% | -28.7% | 2023-03-13 | 1.36 | 482 | 52% | +22.1% | +0.7% | 15% | 1% | 153 / 199 | 17.5 | 27 |
| Db8x4.Q75x50.Dn30x3 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +31.4% | -31.9% | 2023-03-13 | 1.31 | 493 | 50% | +19.3% | +0.0% | 14% | 1% | 124 / 181 | 16.3 | 27 |
| Db8x4.Q75x50.Dn30x3 | month-end | Caution/Exit | monthly EW | storm + trend half | +28.1% | -27.8% | 2018-12-24 | 1.33 | 482 | 52% | +22.1% | +0.7% | 15% | 1% | 153 / 199 | 17.5 | 27 |
| Db8x4.Q75x50.Dn30x3 | month-end | Caution/Exit | monthly EW | storm + trend out | +24.4% | -30.9% | 2019-02-13 | 1.22 | 482 | 52% | +22.1% | +0.7% | 15% | 1% | 153 / 199 | 17.5 | 27 |
| Db8x4.Q75x50.Dn30x3 | month-end | Caution/Exit | monthly EW | trend half | +29.4% | -30.0% | 2022-06-13 | 1.34 | 482 | 52% | +22.1% | +0.7% | 15% | 1% | 153 / 199 | 17.5 | 27 |
| Db8x4.Q75x50.Dn30x3 | month-end | Caution/Exit | monthly EW | none | +33.9% | -34.3% | 2020-03-18 | 1.32 | 482 | 52% | +22.1% | +0.7% | 15% | 1% | 153 / 199 | 17.5 | 27 |
| Db8x4.Q75x50.Dn25x5 | daily | Caution/Exit | drift | storm | +31.1% | -35.7% | 2026-11-20 | 1.32 | 927 | 38% | +9.3% | -2.7% | 8% | 0% | 56 / 96 | 16.2 | 25 |
| Db8x4.Q75x50.Dn25x5 | daily | Caution/Exit | monthly EW | storm | +30.0% | -33.3% | 2026-11-20 | 1.32 | 927 | 38% | +9.3% | -2.7% | 8% | 0% | 56 / 96 | 16.2 | 25 |
| Db8x4.Q75x50.Dn25x5 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +30.8% | -31.8% | 2026-11-20 | 1.34 | 801 | 40% | +10.2% | -2.0% | 9% | 0% | 76 / 105 | 15.4 | 25 |
| Db8x4.Q75x50.Dn25x5 | daily, 3-day confirmation | Caution/Exit | drift | storm | +34.6% | -32.5% | 2023-02-22 | 1.42 | 535 | 46% | +15.9% | -1.4% | 13% | 0% | 102 / 147 | 14.3 | 25 |
| Db8x4.Q75x50.Dn25x5 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +33.7% | -31.4% | 2023-02-22 | 1.45 | 535 | 46% | +15.9% | -1.4% | 13% | 0% | 102 / 147 | 14.3 | 25 |
| Db8x4.Q75x50.Dn25x5 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +31.0% | -29.9% | 2023-02-23 | 1.36 | 477 | 46% | +13.0% | -1.6% | 12% | 0% | 103 / 147 | 12.8 | 25 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | Caution/Exit | drift | storm | +33.5% | -31.3% | 2023-02-22 | 1.37 | 443 | 50% | +19.4% | +0.0% | 15% | 2% | 134 / 178 | 14.4 | 25 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +32.8% | -30.1% | 2023-02-22 | 1.42 | 443 | 50% | +19.4% | +0.0% | 15% | 2% | 134 / 178 | 14.4 | 25 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +32.7% | -30.7% | 2023-02-22 | 1.42 | 443 | 50% | +19.5% | +0.1% | 14% | 2% | 134 / 178 | 14.4 | 25 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +30.2% | -29.7% | 2023-02-24 | 1.32 | 413 | 48% | +15.2% | -0.6% | 13% | 1% | 127 / 167 | 12.6 | 25 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +29.3% | -30.1% | 2023-02-22 | 1.40 | 443 | 50% | +19.4% | +0.0% | 15% | 2% | 134 / 178 | 14.4 | 25 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +25.5% | -33.4% | 2019-03-04 | 1.29 | 443 | 50% | +19.4% | +0.0% | 15% | 2% | 134 / 178 | 14.4 | 25 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +31.3% | -31.4% | 2022-02-22 | 1.43 | 443 | 50% | +19.4% | +0.0% | 15% | 2% | 134 / 178 | 14.4 | 25 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +36.3% | -34.7% | 2020-03-23 | 1.41 | 443 | 50% | +19.4% | +0.0% | 15% | 2% | 134 / 178 | 14.4 | 25 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +36.0% | -26.9% | 2025-04-07 | 1.54 | 641 | 51% | +21.8% | +0.7% | 15% | 1% | 133 / 171 | 20.0 | 25 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +36.1% | -28.5% | 2025-04-07 | 1.54 | 641 | 51% | +21.3% | +1.4% | 15% | 1% | 133 / 171 | 20.0 | 25 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +44.3% | -30.5% | 2023-10-26 | 1.63 | 641 | 51% | +21.8% | +0.7% | 15% | 1% | 133 / 171 | 20.0 | 25 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +43.7% | -30.1% | 2023-10-26 | 1.61 | 641 | 51% | +21.3% | +1.4% | 15% | 1% | 133 / 171 | 20.0 | 25 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +33.4% | -28.8% | 2018-12-24 | 1.38 | 533 | 49% | +20.0% | -0.6% | 15% | 2% | 134 / 179 | 17.5 | 25 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +32.0% | -28.1% | 2018-12-24 | 1.41 | 533 | 49% | +20.0% | -0.6% | 15% | 2% | 134 / 179 | 17.5 | 25 |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +30.6% | -27.7% | 2023-02-24 | 1.36 | 534 | 48% | +16.4% | -0.6% | 14% | 1% | 126 / 166 | 16.2 | 25 |
| Db8x4.Q75x50.Dn25x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +30.0% | -31.2% | 2023-02-24 | 1.20 | 424 | 47% | +16.3% | -1.5% | 12% | 0% | 118 / 161 | 12.6 | 25 |
| Db8x4.Q75x50.Dn25x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +29.4% | -30.2% | 2023-02-24 | 1.22 | 424 | 47% | +16.3% | -1.5% | 12% | 0% | 118 / 161 | 12.6 | 25 |
| Db8x4.Q75x50.Dn25x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +30.0% | -31.6% | 2016-04-05 | 1.21 | 396 | 49% | +15.1% | -0.6% | 13% | 1% | 120 / 160 | 11.7 | 25 |
| Db8x4.Q75x50.Dn25x5 | month-end | Caution/Exit | drift | storm | +33.7% | -30.3% | 2023-03-13 | 1.38 | 463 | 51% | +22.8% | +0.7% | 15% | 2% | 153 / 201 | 17.0 | 25 |
| Db8x4.Q75x50.Dn25x5 | month-end | Caution/Exit | monthly EW | storm | +32.1% | -28.9% | 2023-03-13 | 1.40 | 463 | 51% | +22.8% | +0.7% | 15% | 2% | 153 / 201 | 17.0 | 25 |
| Db8x4.Q75x50.Dn25x5 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +32.2% | -32.2% | 2023-03-13 | 1.35 | 473 | 50% | +19.7% | +0.0% | 14% | 1% | 149 / 183 | 15.8 | 25 |
| Db8x4.Q75x50.Dn25x5 | month-end | Caution/Exit | monthly EW | storm + trend half | +28.5% | -28.3% | 2018-12-24 | 1.37 | 463 | 51% | +22.8% | +0.7% | 15% | 2% | 153 / 201 | 17.0 | 25 |
| Db8x4.Q75x50.Dn25x5 | month-end | Caution/Exit | monthly EW | storm + trend out | +24.7% | -31.6% | 2019-02-21 | 1.25 | 463 | 51% | +22.8% | +0.7% | 15% | 2% | 153 / 201 | 17.0 | 25 |
| Db8x4.Q75x50.Dn25x5 | month-end | Caution/Exit | monthly EW | trend half | +30.0% | -30.0% | 2022-06-13 | 1.38 | 463 | 51% | +22.8% | +0.7% | 15% | 2% | 153 / 201 | 17.0 | 25 |
| Db8x4.Q75x50.Dn25x5 | month-end | Caution/Exit | monthly EW | none | +34.7% | -34.3% | 2020-03-18 | 1.36 | 463 | 51% | +22.8% | +0.7% | 15% | 2% | 153 / 201 | 17.0 | 25 |
| Db8x2.Q75x50.Dn30x5 | daily | Caution/Exit | drift | storm | +30.1% | -38.1% | 2026-11-25 | 1.25 | 949 | 37% | +8.6% | -2.8% | 8% | 0% | 54 / 94 | 16.3 | 27 |
| Db8x2.Q75x50.Dn30x5 | daily | Caution/Exit | monthly EW | storm | +28.9% | -35.9% | 2026-11-25 | 1.25 | 949 | 37% | +8.6% | -2.8% | 8% | 0% | 54 / 94 | 16.3 | 27 |
| Db8x2.Q75x50.Dn30x5 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +29.3% | -32.8% | 2026-11-25 | 1.26 | 816 | 40% | +9.3% | -2.3% | 8% | 0% | 74 / 104 | 15.4 | 27 |
| Db8x2.Q75x50.Dn30x5 | daily, 3-day confirmation | Caution/Exit | drift | storm | +34.4% | -31.8% | 2023-02-22 | 1.38 | 556 | 45% | +15.0% | -2.2% | 12% | 1% | 99 / 141 | 14.3 | 27 |
| Db8x2.Q75x50.Dn30x5 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +33.3% | -30.9% | 2023-02-22 | 1.39 | 556 | 45% | +15.0% | -2.2% | 12% | 1% | 99 / 141 | 14.3 | 27 |
| Db8x2.Q75x50.Dn30x5 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +30.9% | -29.0% | 2023-02-24 | 1.31 | 493 | 45% | +12.0% | -2.2% | 11% | 0% | 99 / 140 | 12.6 | 27 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | drift | storm | +33.8% | -30.1% | 2023-02-22 | 1.36 | 457 | 49% | +18.9% | -0.6% | 15% | 2% | 133 / 173 | 14.5 | 27 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +33.0% | -29.2% | 2023-02-22 | 1.40 | 457 | 49% | +18.9% | -0.6% | 15% | 2% | 133 / 173 | 14.5 | 27 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +33.1% | -29.1% | 2023-02-22 | 1.40 | 457 | 49% | +19.0% | -0.8% | 14% | 2% | 133 / 173 | 14.5 | 27 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +30.9% | -28.2% | 2023-02-24 | 1.31 | 429 | 47% | +14.3% | -1.7% | 13% | 1% | 126 / 161 | 12.6 | 27 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +29.7% | -29.2% | 2023-02-22 | 1.39 | 457 | 49% | +18.9% | -0.6% | 15% | 2% | 133 / 173 | 14.5 | 27 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +26.2% | -32.7% | 2019-03-04 | 1.29 | 457 | 49% | +18.9% | -0.6% | 15% | 2% | 133 / 173 | 14.5 | 27 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +31.8% | -30.1% | 2022-02-22 | 1.42 | 457 | 49% | +18.9% | -0.6% | 15% | 2% | 133 / 173 | 14.5 | 27 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +36.6% | -35.0% | 2020-03-23 | 1.40 | 457 | 49% | +18.9% | -0.6% | 15% | 2% | 133 / 173 | 14.5 | 27 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +36.1% | -26.7% | 2025-04-07 | 1.53 | 650 | 50% | +21.5% | +0.1% | 16% | 1% | 132 / 167 | 19.9 | 27 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +36.7% | -28.2% | 2025-04-07 | 1.54 | 650 | 50% | +21.1% | -0.3% | 15% | 1% | 132 / 167 | 19.9 | 27 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +44.9% | -30.5% | 2023-10-26 | 1.64 | 650 | 50% | +21.5% | +0.1% | 16% | 1% | 132 / 167 | 19.9 | 27 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +45.1% | -30.0% | 2023-10-26 | 1.64 | 650 | 50% | +21.1% | -0.3% | 15% | 1% | 132 / 167 | 19.9 | 27 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +32.2% | -30.4% | 2026-11-20 | 1.32 | 544 | 48% | +18.5% | -0.8% | 14% | 2% | 133 / 175 | 17.4 | 27 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +30.7% | -28.2% | 2018-12-24 | 1.33 | 544 | 48% | +18.5% | -0.8% | 14% | 2% | 133 / 175 | 17.4 | 27 |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +29.5% | -27.9% | 2023-03-13 | 1.29 | 550 | 48% | +15.0% | -1.2% | 12% | 1% | 122 / 160 | 16.1 | 27 |
| Db8x2.Q75x50.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +31.3% | -32.0% | 2026-11-25 | 1.21 | 431 | 46% | +15.6% | -2.3% | 11% | 1% | 113 / 155 | 12.3 | 27 |
| Db8x2.Q75x50.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +30.1% | -30.2% | 2023-02-24 | 1.21 | 431 | 46% | +15.6% | -2.3% | 11% | 1% | 113 / 155 | 12.3 | 27 |
| Db8x2.Q75x50.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +29.8% | -31.6% | 2016-04-05 | 1.18 | 402 | 48% | +13.8% | -1.6% | 12% | 1% | 113 / 153 | 11.3 | 27 |
| Db8x2.Q75x50.Dn30x5 | month-end | Caution/Exit | drift | storm | +33.2% | -29.6% | 2023-03-13 | 1.34 | 469 | 52% | +22.5% | +0.9% | 15% | 2% | 153 / 200 | 17.1 | 27 |
| Db8x2.Q75x50.Dn30x5 | month-end | Caution/Exit | monthly EW | storm | +31.6% | -28.7% | 2016-02-09 | 1.35 | 469 | 52% | +22.5% | +0.9% | 15% | 2% | 153 / 200 | 17.1 | 27 |
| Db8x2.Q75x50.Dn30x5 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +31.6% | -31.7% | 2023-03-13 | 1.30 | 479 | 50% | +19.7% | +0.0% | 15% | 2% | 125 / 181 | 15.9 | 27 |
| Db8x2.Q75x50.Dn30x5 | month-end | Caution/Exit | monthly EW | storm + trend half | +28.4% | -27.7% | 2018-12-24 | 1.34 | 469 | 52% | +22.5% | +0.9% | 15% | 2% | 153 / 200 | 17.1 | 27 |
| Db8x2.Q75x50.Dn30x5 | month-end | Caution/Exit | monthly EW | storm + trend out | +24.9% | -30.8% | 2019-02-13 | 1.23 | 469 | 52% | +22.5% | +0.9% | 15% | 2% | 153 / 200 | 17.1 | 27 |
| Db8x2.Q75x50.Dn30x5 | month-end | Caution/Exit | monthly EW | trend half | +29.9% | -30.0% | 2022-06-13 | 1.35 | 469 | 52% | +22.5% | +0.9% | 15% | 2% | 153 / 200 | 17.1 | 27 |
| Db8x2.Q75x50.Dn30x5 | month-end | Caution/Exit | monthly EW | none | +34.2% | -33.9% | 2022-06-13 | 1.32 | 469 | 52% | +22.5% | +0.9% | 15% | 2% | 153 / 200 | 17.1 | 27 |
| Db8x4.Q75x33.Dn30x5 | daily | Caution/Exit | drift | storm | +29.4% | -36.6% | 2026-11-23 | 1.25 | 973 | 37% | +8.3% | -2.8% | 8% | 0% | 53 / 93 | 16.6 | 27 |
| Db8x4.Q75x33.Dn30x5 | daily | Caution/Exit | monthly EW | storm | +28.2% | -34.3% | 2026-11-23 | 1.24 | 973 | 37% | +8.3% | -2.8% | 8% | 0% | 53 / 93 | 16.6 | 27 |
| Db8x4.Q75x33.Dn30x5 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +28.9% | -31.7% | 2026-11-25 | 1.26 | 840 | 39% | +9.1% | -2.4% | 8% | 0% | 70 / 103 | 15.7 | 27 |
| Db8x4.Q75x33.Dn30x5 | daily, 3-day confirmation | Caution/Exit | drift | storm | +33.9% | -31.2% | 2023-02-22 | 1.38 | 571 | 45% | +15.0% | -2.2% | 12% | 1% | 99 / 141 | 14.7 | 27 |
| Db8x4.Q75x33.Dn30x5 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +32.8% | -30.5% | 2023-02-22 | 1.40 | 571 | 45% | +15.0% | -2.2% | 12% | 1% | 99 / 141 | 14.7 | 27 |
| Db8x4.Q75x33.Dn30x5 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +30.5% | -29.0% | 2023-02-21 | 1.32 | 504 | 45% | +12.0% | -2.5% | 11% | 0% | 100 / 142 | 13.0 | 27 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | Caution/Exit | drift | storm | +33.5% | -28.5% | 2023-02-22 | 1.36 | 471 | 49% | +18.6% | -0.6% | 14% | 2% | 132 / 172 | 14.8 | 27 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +32.6% | -27.6% | 2023-02-22 | 1.40 | 471 | 49% | +18.6% | -0.6% | 14% | 2% | 132 / 172 | 14.8 | 27 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +32.5% | -28.0% | 2023-02-22 | 1.40 | 471 | 49% | +18.6% | -0.6% | 14% | 2% | 132 / 172 | 14.8 | 27 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +30.8% | -26.3% | 2023-02-21 | 1.33 | 441 | 47% | +14.2% | -1.7% | 12% | 0% | 126 / 161 | 13.0 | 27 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +29.1% | -27.9% | 2018-12-24 | 1.38 | 471 | 49% | +18.6% | -0.6% | 14% | 2% | 132 / 172 | 14.8 | 27 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +25.3% | -32.8% | 2019-03-04 | 1.27 | 471 | 49% | +18.6% | -0.6% | 14% | 2% | 132 / 172 | 14.8 | 27 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +31.3% | -29.1% | 2018-12-24 | 1.42 | 471 | 49% | +18.6% | -0.6% | 14% | 2% | 132 / 172 | 14.8 | 27 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +36.3% | -35.0% | 2020-03-23 | 1.40 | 471 | 49% | +18.6% | -0.6% | 14% | 2% | 132 / 172 | 14.8 | 27 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +35.9% | -26.7% | 2025-04-07 | 1.54 | 664 | 50% | +21.5% | +0.2% | 15% | 1% | 132 / 168 | 20.4 | 27 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +36.2% | -28.2% | 2025-04-07 | 1.54 | 664 | 51% | +21.0% | +0.5% | 15% | 1% | 132 / 168 | 20.4 | 27 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +44.6% | -30.1% | 2023-10-26 | 1.64 | 664 | 50% | +21.5% | +0.2% | 15% | 1% | 132 / 168 | 20.4 | 27 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +44.4% | -29.7% | 2023-10-26 | 1.64 | 664 | 51% | +21.0% | +0.5% | 15% | 1% | 132 / 168 | 20.4 | 27 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +32.1% | -28.7% | 2018-12-24 | 1.33 | 558 | 48% | +18.3% | -1.5% | 14% | 2% | 132 / 175 | 17.8 | 27 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +30.6% | -28.1% | 2018-12-24 | 1.35 | 558 | 48% | +18.3% | -1.5% | 14% | 2% | 132 / 175 | 17.8 | 27 |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +29.9% | -26.7% | 2025-04-07 | 1.32 | 564 | 47% | +14.9% | -1.7% | 13% | 1% | 122 / 161 | 16.5 | 27 |
| Db8x4.Q75x33.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +31.8% | -31.5% | 2023-02-24 | 1.23 | 439 | 46% | +16.0% | -1.8% | 11% | 1% | 114 / 158 | 12.8 | 27 |
| Db8x4.Q75x33.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +30.6% | -31.0% | 2023-02-24 | 1.23 | 439 | 46% | +16.0% | -1.8% | 11% | 1% | 114 / 158 | 12.8 | 27 |
| Db8x4.Q75x33.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +30.4% | -31.6% | 2016-04-05 | 1.20 | 410 | 48% | +14.3% | -0.9% | 12% | 1% | 116 / 156 | 11.8 | 27 |
| Db8x4.Q75x33.Dn30x5 | month-end | Caution/Exit | drift | storm | +33.1% | -29.4% | 2023-03-13 | 1.35 | 482 | 51% | +22.3% | +0.7% | 15% | 1% | 153 / 199 | 17.5 | 27 |
| Db8x4.Q75x33.Dn30x5 | month-end | Caution/Exit | monthly EW | storm | +31.5% | -28.2% | 2023-03-13 | 1.36 | 482 | 51% | +22.3% | +0.7% | 15% | 1% | 153 / 199 | 17.5 | 27 |
| Db8x4.Q75x33.Dn30x5 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +31.6% | -31.5% | 2023-03-13 | 1.32 | 491 | 49% | +19.5% | +0.0% | 15% | 1% | 124 / 181 | 16.2 | 27 |
| Db8x4.Q75x33.Dn30x5 | month-end | Caution/Exit | monthly EW | storm + trend half | +28.1% | -27.8% | 2018-12-24 | 1.34 | 482 | 51% | +22.3% | +0.7% | 15% | 1% | 153 / 199 | 17.5 | 27 |
| Db8x4.Q75x33.Dn30x5 | month-end | Caution/Exit | monthly EW | storm + trend out | +24.6% | -30.9% | 2019-02-13 | 1.23 | 482 | 51% | +22.3% | +0.7% | 15% | 1% | 153 / 199 | 17.5 | 27 |
| Db8x4.Q75x33.Dn30x5 | month-end | Caution/Exit | monthly EW | trend half | +29.7% | -30.0% | 2022-06-13 | 1.36 | 482 | 51% | +22.3% | +0.7% | 15% | 1% | 153 / 199 | 17.5 | 27 |
| Db8x4.Q75x33.Dn30x5 | month-end | Caution/Exit | monthly EW | none | +34.2% | -34.3% | 2020-03-18 | 1.34 | 482 | 51% | +22.3% | +0.7% | 15% | 1% | 153 / 199 | 17.5 | 27 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily | Caution/Exit | drift | storm | +28.7% | -36.4% | 2026-11-20 | 1.22 | 880 | 37% | +7.7% | -3.0% | 7% | 0% | 54 / 94 | 15.1 | 24 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily | Caution/Exit | monthly EW | storm | +28.1% | -33.6% | 2026-11-20 | 1.24 | 880 | 37% | +7.7% | -3.0% | 7% | 0% | 54 / 94 | 15.1 | 24 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +27.6% | -31.1% | 2026-11-20 | 1.23 | 768 | 39% | +8.2% | -2.5% | 7% | 0% | 70 / 102 | 14.3 | 24 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 3-day confirmation | Caution/Exit | drift | storm | +32.7% | -27.5% | 2023-02-10 | 1.35 | 511 | 44% | +13.5% | -2.3% | 11% | 0% | 99 / 143 | 13.4 | 24 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +32.8% | -26.7% | 2023-02-10 | 1.40 | 511 | 44% | +13.5% | -2.3% | 11% | 0% | 99 / 143 | 13.4 | 24 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +29.2% | -27.0% | 2018-12-24 | 1.29 | 450 | 43% | +11.1% | -2.9% | 11% | 0% | 99 / 142 | 11.7 | 24 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | drift | storm | +33.9% | -26.8% | 2023-02-22 | 1.37 | 426 | 51% | +18.2% | +0.4% | 14% | 1% | 132 / 174 | 13.6 | 24 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +33.8% | -26.0% | 2023-02-22 | 1.44 | 426 | 51% | +18.2% | +0.4% | 14% | 1% | 132 / 174 | 13.6 | 24 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +33.7% | -26.1% | 2025-04-07 | 1.44 | 426 | 50% | +18.2% | +0.5% | 13% | 1% | 132 / 174 | 13.6 | 24 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +29.8% | -27.7% | 2018-12-24 | 1.30 | 394 | 48% | +13.4% | -1.6% | 13% | 0% | 122 / 163 | 11.8 | 24 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +29.9% | -27.3% | 2018-12-24 | 1.42 | 426 | 51% | +18.2% | +0.4% | 14% | 1% | 132 / 174 | 13.6 | 24 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +25.8% | -33.4% | 2019-03-04 | 1.29 | 426 | 51% | +18.2% | +0.4% | 14% | 1% | 132 / 174 | 13.6 | 24 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +31.4% | -30.9% | 2022-06-13 | 1.43 | 426 | 51% | +18.2% | +0.4% | 14% | 1% | 132 / 174 | 13.6 | 24 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +36.5% | -36.9% | 2022-06-13 | 1.40 | 426 | 51% | +18.2% | +0.4% | 14% | 1% | 132 / 174 | 13.6 | 24 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +36.5% | -25.0% | 2025-04-07 | 1.55 | 624 | 51% | +21.0% | +0.5% | 15% | 1% | 126 / 166 | 19.0 | 24 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +36.5% | -26.8% | 2025-04-07 | 1.55 | 624 | 51% | +20.5% | +1.0% | 15% | 1% | 126 / 166 | 19.0 | 24 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +45.7% | -31.6% | 2023-10-27 | 1.65 | 624 | 51% | +21.0% | +0.5% | 15% | 1% | 126 / 166 | 19.0 | 24 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +44.7% | -31.6% | 2023-10-27 | 1.63 | 624 | 51% | +20.5% | +1.0% | 15% | 1% | 126 / 166 | 19.0 | 24 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +32.8% | -28.0% | 2026-11-20 | 1.35 | 510 | 51% | +18.5% | +0.3% | 14% | 1% | 136 / 178 | 16.6 | 24 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +31.9% | -26.2% | 2018-12-24 | 1.40 | 510 | 51% | +18.5% | +0.3% | 14% | 1% | 136 / 178 | 16.6 | 24 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +29.2% | -26.2% | 2025-04-07 | 1.31 | 516 | 49% | +14.3% | -0.5% | 13% | 1% | 124 / 162 | 15.3 | 24 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +28.7% | -31.2% | 2026-12-14 | 1.14 | 388 | 48% | +14.9% | -1.2% | 10% | 1% | 118 / 160 | 11.5 | 24 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +28.0% | -31.2% | 2016-02-09 | 1.15 | 388 | 48% | +14.9% | -1.2% | 10% | 1% | 118 / 160 | 11.5 | 24 |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.5% | -36.1% | 2019-01-14 | 1.10 | 364 | 49% | +12.6% | -0.5% | 11% | 1% | 124 / 156 | 10.5 | 24 |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit | drift | storm | +32.4% | -28.1% | 2025-04-07 | 1.33 | 442 | 52% | +21.6% | +1.6% | 15% | 1% | 153 / 201 | 16.2 | 24 |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit | monthly EW | storm | +31.4% | -26.4% | 2023-03-13 | 1.36 | 442 | 52% | +21.6% | +1.6% | 15% | 1% | 153 / 201 | 16.2 | 24 |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +30.0% | -29.7% | 2023-03-13 | 1.29 | 450 | 51% | +17.7% | +0.6% | 14% | 1% | 150 / 181 | 14.8 | 24 |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit | monthly EW | storm + trend half | +27.4% | -26.1% | 2018-12-24 | 1.33 | 442 | 52% | +21.6% | +1.6% | 15% | 1% | 153 / 201 | 16.2 | 24 |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit | monthly EW | storm + trend out | +23.2% | -31.8% | 2019-03-04 | 1.19 | 442 | 52% | +21.6% | +1.6% | 15% | 1% | 153 / 201 | 16.2 | 24 |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit | monthly EW | trend half | +28.6% | -31.1% | 2022-06-13 | 1.33 | 442 | 52% | +21.6% | +1.6% | 15% | 1% | 153 / 201 | 16.2 | 24 |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit | monthly EW | none | +33.5% | -36.1% | 2022-06-13 | 1.31 | 442 | 52% | +21.6% | +1.6% | 15% | 1% | 153 / 201 | 16.2 | 24 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily | Caution/Exit | drift | storm | +26.8% | -37.1% | 2026-11-20 | 1.18 | 996 | 36% | +7.4% | -2.9% | 7% | 0% | 56 / 95 | 17.3 | 28 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily | Caution/Exit | monthly EW | storm | +26.1% | -34.3% | 2026-11-20 | 1.20 | 996 | 36% | +7.4% | -2.9% | 7% | 0% | 56 / 95 | 17.3 | 28 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.4% | -32.0% | 2026-11-20 | 1.18 | 879 | 38% | +7.8% | -2.5% | 7% | 0% | 73 / 102 | 16.4 | 28 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.9% | -26.9% | 2023-02-10 | 1.26 | 581 | 43% | +12.6% | -2.8% | 11% | 0% | 99 / 143 | 15.2 | 28 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.9% | -26.1% | 2023-02-10 | 1.30 | 581 | 43% | +12.6% | -2.8% | 11% | 0% | 99 / 143 | 15.2 | 28 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.3% | -28.2% | 2020-04-09 | 1.19 | 522 | 42% | +10.3% | -3.6% | 10% | 0% | 99 / 142 | 13.5 | 28 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | drift | storm | +30.9% | -26.1% | 2023-02-22 | 1.31 | 485 | 49% | +16.9% | -0.4% | 13% | 1% | 126 / 172 | 15.3 | 28 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +30.7% | -25.4% | 2023-02-22 | 1.37 | 485 | 49% | +16.9% | -0.4% | 13% | 1% | 126 / 172 | 15.3 | 28 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +30.5% | -26.1% | 2025-04-07 | 1.36 | 485 | 49% | +16.9% | -0.8% | 13% | 1% | 126 / 172 | 15.3 | 28 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.7% | -25.7% | 2018-12-24 | 1.23 | 455 | 46% | +12.6% | -1.9% | 12% | 0% | 118 / 161 | 13.4 | 28 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +27.4% | -26.1% | 2018-12-24 | 1.35 | 485 | 49% | +16.9% | -0.4% | 13% | 1% | 126 / 172 | 15.3 | 28 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +23.8% | -32.2% | 2019-03-04 | 1.24 | 485 | 49% | +16.9% | -0.4% | 13% | 1% | 126 / 172 | 15.3 | 28 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +28.7% | -31.0% | 2022-06-13 | 1.35 | 485 | 49% | +16.9% | -0.4% | 13% | 1% | 126 / 172 | 15.3 | 28 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +33.1% | -36.9% | 2022-06-13 | 1.32 | 485 | 49% | +16.9% | -0.4% | 13% | 1% | 126 / 172 | 15.3 | 28 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +34.4% | -24.8% | 2025-04-07 | 1.50 | 679 | 50% | +20.2% | +0.1% | 15% | 1% | 124 / 166 | 20.6 | 28 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +34.3% | -26.7% | 2025-04-07 | 1.49 | 679 | 50% | +19.7% | +0.1% | 15% | 1% | 124 / 166 | 20.6 | 28 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +43.2% | -31.2% | 2023-10-27 | 1.60 | 679 | 50% | +20.2% | +0.1% | 15% | 1% | 124 / 166 | 20.6 | 28 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +42.0% | -31.7% | 2023-10-27 | 1.57 | 679 | 50% | +19.7% | +0.1% | 15% | 1% | 124 / 166 | 20.6 | 28 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +30.1% | -27.9% | 2026-11-20 | 1.30 | 577 | 49% | +16.6% | -0.7% | 13% | 1% | 132 / 176 | 18.5 | 28 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +29.3% | -26.6% | 2018-12-24 | 1.34 | 577 | 49% | +16.6% | -0.7% | 13% | 1% | 132 / 176 | 18.5 | 28 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.9% | -26.8% | 2018-12-24 | 1.26 | 583 | 47% | +13.2% | -1.6% | 12% | 1% | 120 / 162 | 17.2 | 28 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.9% | -31.0% | 2026-12-14 | 1.12 | 453 | 45% | +13.0% | -2.9% | 10% | 1% | 114 / 158 | 13.2 | 28 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.1% | -27.6% | 2020-03-12 | 1.13 | 453 | 45% | +13.0% | -2.9% | 10% | 1% | 114 / 158 | 13.2 | 28 |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.1% | -34.1% | 2016-05-06 | 1.06 | 427 | 46% | +11.1% | -2.5% | 11% | 0% | 115 / 155 | 12.2 | 28 |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit | drift | storm | +29.9% | -27.8% | 2025-04-07 | 1.28 | 502 | 51% | +19.9% | +0.6% | 14% | 1% | 153 / 200 | 18.4 | 28 |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit | monthly EW | storm | +29.2% | -25.7% | 2025-04-07 | 1.31 | 502 | 51% | +19.9% | +0.6% | 14% | 1% | 153 / 200 | 18.4 | 28 |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.8% | -28.3% | 2023-03-13 | 1.24 | 510 | 50% | +16.9% | +0.5% | 13% | 1% | 151 / 183 | 17.0 | 28 |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.8% | -27.0% | 2018-12-24 | 1.28 | 502 | 51% | +19.9% | +0.6% | 14% | 1% | 153 / 200 | 18.4 | 28 |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.2% | -31.4% | 2019-03-04 | 1.17 | 502 | 51% | +19.9% | +0.6% | 14% | 1% | 153 / 200 | 18.4 | 28 |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit | monthly EW | trend half | +27.0% | -30.0% | 2022-06-13 | 1.29 | 502 | 51% | +19.9% | +0.6% | 14% | 1% | 153 / 200 | 18.4 | 28 |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | Caution/Exit | monthly EW | none | +31.2% | -35.1% | 2022-06-13 | 1.26 | 502 | 51% | +19.9% | +0.6% | 14% | 1% | 153 / 200 | 18.4 | 28 |
| S&P 500 | | | | | +12.3% | -33.9% | 2020-03-23 | 0.78 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db8x4.Q75x50.Dn30x5 | Db8x4.Q75x50.Dn30x3 | Db8x4.Q75x50.Dn25x5 | Db8x2.Q75x50.Dn30x5 | Db8x4.Q75x33.Dn30x5 | Db8x4.Q100x50.U75x100.Dn30x5 | Db10x5.Q100x50.U75x100.Dn30x5 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +24.8% | +34.7% | +33.5% | +34.7% | +36.4% | +35.4% | +30.6% | +20.3% | +13.4% |
| 2013 | +42.1% | +54.3% | +56.1% | +54.3% | +59.6% | +54.1% | +50.5% | +46.5% | +29.6% |
| 2014 | +9.8% | +17.4% | +18.3% | +17.4% | +20.1% | +17.4% | +19.4% | +11.3% | +11.4% |
| 2015 | +18.0% | +25.1% | +25.1% | +25.1% | +24.0% | +25.3% | +25.2% | +22.1% | -0.7% |
| 2016 | +3.5% | +13.1% | +13.1% | +13.1% | +9.6% | +10.6% | +11.0% | +6.7% | +9.5% |
| 2017 | +57.4% | +86.2% | +88.3% | +86.2% | +85.8% | +86.2% | +72.6% | +66.5% | +19.4% |
| 2018 | +1.6% | +11.5% | +11.4% | +12.5% | +12.7% | +11.5% | +20.5% | +21.1% | -6.2% |
| 2019 | +49.9% | +49.8% | +49.8% | +50.6% | +49.8% | +49.8% | +35.5% | +33.3% | +28.9% |
| 2020 | +73.4% | +122.5% | +122.5% | +115.4% | +122.5% | +122.2% | +111.2% | +84.8% | +16.3% |
| 2021 | +37.6% | +46.6% | +42.9% | +46.1% | +42.9% | +42.2% | +71.7% | +77.3% | +26.9% |
| 2022 | -15.8% | -18.5% | -18.1% | -19.3% | -18.1% | -16.0% | -17.4% | -17.0% | -19.4% |
| 2023 | +19.1% | +31.7% | +32.4% | +32.6% | +34.0% | +32.6% | +40.1% | +40.6% | +24.2% |
| 2024 | +36.8% | +35.0% | +35.2% | +40.0% | +35.7% | +36.5% | +46.1% | +45.3% | +23.3% |
| 2025 | +31.1% | +19.5% | +20.4% | +17.7% | +20.1% | +19.5% | +18.2% | +23.3% | +16.4% |
| 2026 | +9.6% | +15.8% | +13.5% | +17.2% | +13.7% | +13.8% | +19.0% | +18.5% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db8x4.Q75x50.Dn30x5 | Db8x4.Q75x50.Dn30x3 | Db8x4.Q75x50.Dn25x5 | Db8x2.Q75x50.Dn30x5 | Db8x4.Q75x33.Dn30x5 | Db8x4.Q100x50.U75x100.Dn30x5 | Db10x5.Q100x50.U75x100.Dn30x5 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +17.9% | +20.1% | +19.5% | +20.1% | +22.7% | +22.8% | +10.4% | +5.6% | +13.4% |
| 2013 | +43.6% | +56.2% | +57.1% | +56.2% | +57.5% | +57.9% | +51.0% | +57.3% | +29.6% |
| 2014 | +13.7% | +12.2% | +12.2% | +12.2% | +14.1% | +12.2% | +7.1% | +10.3% | +11.4% |
| 2015 | +20.4% | +20.4% | +20.4% | +20.4% | +18.4% | +20.2% | +21.6% | +19.9% | -0.7% |
| 2016 | +3.9% | +15.3% | +15.3% | +15.3% | +16.0% | +13.6% | +8.6% | +6.6% | +9.5% |
| 2017 | +53.4% | +80.2% | +82.6% | +80.2% | +83.8% | +79.9% | +69.5% | +62.4% | +19.4% |
| 2018 | -0.6% | +9.8% | +9.2% | +12.0% | +9.9% | +10.7% | +19.0% | +17.8% | -6.2% |
| 2019 | +57.2% | +61.8% | +61.8% | +63.3% | +56.4% | +61.8% | +53.8% | +48.7% | +28.9% |
| 2020 | +82.8% | +119.1% | +104.5% | +123.1% | +103.3% | +103.4% | +123.1% | +86.5% | +16.3% |
| 2021 | +32.5% | +36.0% | +33.6% | +33.3% | +31.4% | +30.3% | +46.3% | +46.4% | +26.9% |
| 2022 | -15.8% | -17.5% | -17.3% | -18.0% | -17.3% | -16.4% | -17.4% | -16.7% | -19.4% |
| 2023 | +18.1% | +34.4% | +32.1% | +33.7% | +34.9% | +33.5% | +41.4% | +43.0% | +24.2% |
| 2024 | +44.3% | +54.2% | +53.8% | +51.8% | +55.0% | +54.6% | +54.2% | +52.6% | +23.3% |
| 2025 | +34.6% | +26.6% | +29.2% | +22.2% | +30.6% | +27.7% | +25.2% | +28.2% | +16.4% |
| 2026 | +11.5% | +9.0% | +8.5% | +12.4% | +6.4% | +8.5% | +11.3% | +10.1% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db8x4.Q75x50.Dn30x5 | Db8x4.Q75x50.Dn30x3 | Db8x4.Q75x50.Dn25x5 | Db8x2.Q75x50.Dn30x5 | Db8x4.Q75x33.Dn30x5 | Db8x4.Q100x50.U75x100.Dn30x5 | Db10x5.Q100x50.U75x100.Dn30x5 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +25.0% | +35.6% | +34.4% | +35.6% | +37.4% | +36.6% | +30.3% | +20.3% | +13.4% |
| 2013 | +43.4% | +58.7% | +60.9% | +58.7% | +64.8% | +58.4% | +51.3% | +47.3% | +29.6% |
| 2014 | +13.2% | +28.0% | +28.9% | +28.0% | +30.5% | +28.1% | +29.6% | +19.3% | +11.4% |
| 2015 | +19.1% | +28.5% | +28.5% | +28.5% | +27.8% | +28.8% | +28.0% | +23.8% | -0.7% |
| 2016 | +1.9% | +11.0% | +11.0% | +11.0% | +6.5% | +7.9% | +8.4% | +4.9% | +9.5% |
| 2017 | +58.9% | +87.5% | +89.5% | +87.5% | +87.6% | +87.5% | +74.3% | +68.8% | +19.4% |
| 2018 | +1.1% | +12.4% | +12.5% | +13.4% | +13.8% | +12.4% | +20.8% | +21.1% | -6.2% |
| 2019 | +49.3% | +46.8% | +46.8% | +47.1% | +46.8% | +46.8% | +32.3% | +30.8% | +28.9% |
| 2020 | +76.4% | +130.6% | +130.6% | +121.5% | +130.6% | +130.2% | +116.9% | +90.3% | +16.3% |
| 2021 | +38.1% | +44.4% | +40.8% | +43.4% | +40.8% | +40.7% | +67.8% | +73.8% | +26.9% |
| 2022 | -16.0% | -19.1% | -18.6% | -19.8% | -18.6% | -16.4% | -17.7% | -17.2% | -19.4% |
| 2023 | +17.9% | +29.9% | +30.5% | +30.6% | +32.1% | +30.6% | +38.9% | +39.1% | +24.2% |
| 2024 | +38.7% | +34.7% | +34.7% | +39.3% | +35.4% | +36.1% | +43.0% | +42.3% | +23.3% |
| 2025 | +30.7% | +16.9% | +17.7% | +14.8% | +17.4% | +16.9% | +15.9% | +20.9% | +16.4% |
| 2026 | +14.8% | +15.7% | +13.5% | +17.2% | +13.5% | +13.7% | +17.3% | +17.7% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +61.0% | +108.3% | +18.1% | +68.6% |  | +64.0% |
| G15.Q75.G67 | daily | monthly EW | storm | +60.7% | +105.0% | +19.3% | +65.4% |  | +62.6% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +64.5% | +122.1% | +17.8% | +63.7% |  | +67.0% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +64.9% | +117.1% | +18.1% | +60.7% |  | +65.2% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +60.4% | +116.0% | +18.8% | +71.8% |  | +66.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +60.9% | +112.5% | +20.0% | +68.1% |  | +65.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +58.3% | +110.7% | +20.0% | +66.8% |  | +63.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +62.3% | +110.6% | +20.8% | +62.4% |  | +64.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +63.0% | +111.3% | +21.3% | +59.8% |  | +63.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +61.3% | +104.4% | +22.6% | +58.1% |  | +61.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +60.7% | +109.5% | +24.7% | +63.0% |  | +64.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +64.9% | +125.7% | +22.4% | +71.9% |  | +71.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +63.5% | +123.9% | +22.4% | +67.2% |  | +69.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +68.0% | +126.1% | +20.3% | +67.3% |  | +70.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +41.9% | +84.2% | +17.3% | +53.7% |  | +49.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +24.7% | +59.3% | +14.6% | +39.9% |  | +34.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +46.4% | +96.5% | +23.1% | +58.5% |  | +56.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +70.9% | +141.0% | +32.2% | +78.8% |  | +80.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +31.9% | +73.1% | +15.0% | +45.7% |  | +41.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +37.3% | +87.1% | +21.9% | +43.4% |  | +47.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +31.9% | +70.4% | +17.3% | +45.7% |  | +41.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +35.6% | +86.5% | +14.8% | +41.1% |  | +44.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +101.8% | +192.5% | +15.6% | +106.2% |  | +104.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +74.9% | +128.4% | +15.3% | +77.3% |  | +74.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +74.9% | +127.3% | +16.4% | +70.7% |  | +72.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +64.2% | +97.6% | +20.0% | +66.5% |  | +62.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +67.4% | +109.4% | +20.0% | +71.2% |  | +67.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +98.3% | +151.8% | +20.0% | +92.8% |  | +90.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +70.5% | +121.3% | +20.0% | +76.5% |  | +72.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +101.8% | +165.4% | +20.0% | +98.5% |  | +96.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +101.0% | +169.7% | +20.0% | +100.8% |  | +97.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +67.6% | +122.9% | +20.0% | +71.9% |  | +70.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +96.2% | +172.7% | +20.0% | +91.4% |  | +95.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +98.3% | +189.9% | +20.0% | +98.7% |  | +101.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +98.8% | +195.1% | +20.0% | +102.3% |  | +104.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +60.9% | +112.5% | +19.9% | +68.1% |  | +65.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +101.8% | +192.5% | +19.9% | +106.2% |  | +105.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +101.8% | +192.5% | +20.0% | +106.2% |  | +105.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +60.9% | +112.5% | +15.6% | +68.1% |  | +64.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +60.9% | +112.5% | +38.9% | +68.1% |  | +70.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +60.9% | +112.5% | +13.3% | +68.1% |  | +63.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +60.9% | +112.5% | +15.6% | +68.1% |  | +64.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +60.9% | +112.5% | +36.8% | +68.1% |  | +69.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +60.9% | +112.5% | +19.7% | +68.1% |  | +65.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +101.8% | +192.5% | +19.7% | +106.2% |  | +105.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +101.8% | +192.5% | +43.8% | +106.2% |  | +111.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +101.8% | +192.5% | +19.4% | +106.2% |  | +105.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +101.8% | +192.5% | +19.7% | +106.2% |  | +105.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +101.8% | +192.5% | +41.7% | +106.2% |  | +110.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +63.1% | +144.1% | +41.4% | +106.2% |  | +88.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +72.8% | +174.9% | +41.7% | +106.2% |  | +98.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +82.8% | +187.2% | +41.7% | +106.2% |  | +104.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +90.8% | +190.2% | +41.7% | +106.2% |  | +107.2% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +58.6% | +115.0% | +18.3% | +83.0% |  | +68.7% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +58.5% | +111.9% | +20.1% | +77.5% |  | +67.0% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +68.3% | +141.9% | +31.6% | +89.5% |  | +82.8% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +96.4% | +191.4% | +36.4% | +120.5% |  | +111.2% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +52.7% | +113.8% | +14.1% | +79.4% |  | +65.0% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +52.4% | +110.8% | +14.3% | +75.9% |  | +63.3% |
| G15.Q75.G67 | month-end | drift | storm | +65.5% | +126.5% | +17.5% | +78.0% |  | +71.9% |
| G15.Q75.G67 | month-end | monthly EW | storm | +65.4% | +122.4% | +18.9% | +73.3% |  | +70.0% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +44.0% | +88.3% | +15.9% | +57.8% |  | +51.5% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +24.9% | +58.9% | +12.9% | +43.2% |  | +35.0% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +47.5% | +102.3% | +23.2% | +62.9% |  | +59.0% |
| G15.Q75.G67 | month-end | monthly EW | none | +73.3% | +155.9% | +30.9% | +84.7% |  | +86.2% |
| Db8x4.Q75x50.Dn30x5 | daily | drift | storm | +63.2% | +175.7% | +31.0% | +48.1% |  | +79.5% |
| Db8x4.Q75x50.Dn30x5 | daily | monthly EW | storm | +66.1% | +174.2% | +32.1% | +44.8% |  | +79.3% |
| Db8x4.Q75x50.Dn30x5 | daily, 3-day confirmation | drift | storm | +62.5% | +188.0% | +30.6% | +35.5% |  | +79.2% |
| Db8x4.Q75x50.Dn30x5 | daily, 3-day confirmation | monthly EW | storm | +65.5% | +184.3% | +30.4% | +35.1% |  | +78.8% |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | drift | storm | +59.0% | +175.7% | +31.0% | +47.0% |  | +78.2% |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | monthly EW | storm | +62.2% | +169.1% | +32.9% | +45.8% |  | +77.5% |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +60.0% | +161.9% | +34.3% | +44.8% |  | +75.3% |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | monthly EW | storm + trend half | +42.5% | +128.7% | +29.0% | +31.8% |  | +58.0% |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | monthly EW | storm + trend out | +24.7% | +93.4% | +25.2% | +18.7% |  | +40.5% |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | monthly EW | trend half | +47.4% | +140.3% | +36.1% | +35.3% |  | +64.8% |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation | monthly EW | none | +72.9% | +196.2% | +46.5% | +53.6% |  | +92.3% |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation, list join | drift | storm | +62.5% | +180.5% | +33.2% | +63.6% |  | +84.9% |
| Db8x4.Q75x50.Dn30x5 | daily, 5-day confirmation, list join | monthly EW | storm | +64.7% | +175.3% | +35.5% | +58.9% |  | +83.6% |
| Db8x4.Q75x50.Dn30x5 | daily, Breakout/Pullback/Ignition events only | drift | storm | +60.0% | +180.7% | +20.1% | +44.7% |  | +76.4% |
| Db8x4.Q75x50.Dn30x5 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +62.9% | +178.1% | +19.7% | +41.5% |  | +75.6% |
| Db8x4.Q75x50.Dn30x5 | month-end | drift | storm | +72.2% | +177.0% | +33.3% | +70.1% |  | +88.2% |
| Db8x4.Q75x50.Dn30x5 | month-end | monthly EW | storm | +73.1% | +165.1% | +35.4% | +64.7% |  | +84.6% |
| Db8x4.Q75x50.Dn30x5 | month-end | monthly EW | storm + trend half | +49.8% | +120.1% | +31.0% | +48.3% |  | +62.3% |
| Db8x4.Q75x50.Dn30x5 | month-end | monthly EW | storm + trend out | +29.2% | +81.9% | +26.6% | +33.2% |  | +42.7% |
| Db8x4.Q75x50.Dn30x5 | month-end | monthly EW | trend half | +54.0% | +134.4% | +38.7% | +53.0% |  | +70.0% |
| Db8x4.Q75x50.Dn30x5 | month-end | monthly EW | none | +82.5% | +199.5% | +47.9% | +75.2% |  | +101.3% |
| Db8x4.Q75x50.Dn30x3 | daily | drift | storm | +63.2% | +159.1% | +30.1% | +45.9% |  | +74.6% |
| Db8x4.Q75x50.Dn30x3 | daily | monthly EW | storm | +66.1% | +157.2% | +31.0% | +43.5% |  | +74.5% |
| Db8x4.Q75x50.Dn30x3 | daily, 3-day confirmation | drift | storm | +62.6% | +186.2% | +32.0% | +35.4% |  | +79.0% |
| Db8x4.Q75x50.Dn30x3 | daily, 3-day confirmation | monthly EW | storm | +65.5% | +182.7% | +31.9% | +34.8% |  | +78.7% |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | drift | storm | +59.0% | +173.9% | +31.6% | +48.9% |  | +78.4% |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | monthly EW | storm | +62.2% | +167.5% | +33.6% | +47.7% |  | +77.8% |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +60.0% | +160.5% | +34.2% | +46.7% |  | +75.4% |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | monthly EW | storm + trend half | +42.5% | +127.3% | +30.1% | +33.7% |  | +58.4% |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | monthly EW | storm + trend out | +24.7% | +92.3% | +26.5% | +20.4% |  | +41.0% |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | monthly EW | trend half | +47.4% | +138.9% | +32.1% | +37.3% |  | +63.9% |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation | monthly EW | none | +72.9% | +194.4% | +42.6% | +55.7% |  | +91.4% |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation, list join | drift | storm | +62.5% | +161.1% | +32.9% | +66.6% |  | +80.8% |
| Db8x4.Q75x50.Dn30x3 | daily, 5-day confirmation, list join | monthly EW | storm | +64.7% | +154.9% | +35.2% | +62.5% |  | +79.3% |
| Db8x4.Q75x50.Dn30x3 | daily, Breakout/Pullback/Ignition events only | drift | storm | +58.0% | +165.8% | +20.5% | +45.0% |  | +72.3% |
| Db8x4.Q75x50.Dn30x3 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +61.0% | +163.4% | +20.2% | +42.2% |  | +71.7% |
| Db8x4.Q75x50.Dn30x3 | month-end | drift | storm | +72.2% | +159.2% | +31.4% | +72.5% |  | +83.8% |
| Db8x4.Q75x50.Dn30x3 | month-end | monthly EW | storm | +73.1% | +145.6% | +33.2% | +68.0% |  | +80.0% |
| Db8x4.Q75x50.Dn30x3 | month-end | monthly EW | storm + trend half | +49.8% | +110.1% | +29.1% | +51.1% |  | +60.0% |
| Db8x4.Q75x50.Dn30x3 | month-end | monthly EW | storm + trend out | +29.2% | +79.0% | +25.0% | +35.5% |  | +42.2% |
| Db8x4.Q75x50.Dn30x3 | month-end | monthly EW | trend half | +54.0% | +123.8% | +34.4% | +56.0% |  | +67.1% |
| Db8x4.Q75x50.Dn30x3 | month-end | monthly EW | none | +82.5% | +177.5% | +42.7% | +78.9% |  | +95.4% |
| Db8x4.Q75x50.Dn25x5 | daily | drift | storm | +66.2% | +184.9% | +31.4% | +49.1% |  | +82.9% |
| Db8x4.Q75x50.Dn25x5 | daily | monthly EW | storm | +69.5% | +182.4% | +32.6% | +46.0% |  | +82.6% |
| Db8x4.Q75x50.Dn25x5 | daily, 3-day confirmation | drift | storm | +67.3% | +182.5% | +31.1% | +35.5% |  | +79.1% |
| Db8x4.Q75x50.Dn25x5 | daily, 3-day confirmation | monthly EW | storm | +70.4% | +179.1% | +31.0% | +34.5% |  | +78.7% |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | drift | storm | +59.4% | +166.6% | +31.7% | +49.7% |  | +76.9% |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | monthly EW | storm | +63.1% | +161.0% | +33.8% | +48.1% |  | +76.5% |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +60.4% | +154.0% | +33.9% | +46.5% |  | +73.7% |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | monthly EW | storm + trend half | +42.4% | +121.2% | +30.1% | +34.3% |  | +57.0% |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | monthly EW | storm + trend out | +23.8% | +86.6% | +26.4% | +21.4% |  | +39.6% |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | monthly EW | trend half | +47.2% | +132.5% | +36.8% | +37.9% |  | +63.6% |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation | monthly EW | none | +73.9% | +187.3% | +46.1% | +55.9% |  | +90.8% |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation, list join | drift | storm | +62.3% | +188.0% | +34.6% | +67.6% |  | +88.1% |
| Db8x4.Q75x50.Dn25x5 | daily, 5-day confirmation, list join | monthly EW | storm | +64.8% | +180.6% | +37.1% | +62.9% |  | +86.4% |
| Db8x4.Q75x50.Dn25x5 | daily, Breakout/Pullback/Ignition events only | drift | storm | +63.5% | +181.7% | +20.3% | +29.0% |  | +73.6% |
| Db8x4.Q75x50.Dn25x5 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +66.8% | +179.5% | +19.9% | +28.9% |  | +73.8% |
| Db8x4.Q75x50.Dn25x5 | month-end | drift | storm | +73.0% | +185.1% | +33.0% | +70.1% |  | +90.3% |
| Db8x4.Q75x50.Dn25x5 | month-end | monthly EW | storm | +74.8% | +170.7% | +34.8% | +64.0% |  | +86.0% |
| Db8x4.Q75x50.Dn25x5 | month-end | monthly EW | storm + trend half | +51.0% | +122.6% | +31.4% | +49.2% |  | +63.5% |
| Db8x4.Q75x50.Dn25x5 | month-end | monthly EW | storm + trend out | +30.0% | +82.2% | +28.0% | +35.3% |  | +43.9% |
| Db8x4.Q75x50.Dn25x5 | month-end | monthly EW | trend half | +55.3% | +137.1% | +38.7% | +53.6% |  | +71.2% |
| Db8x4.Q75x50.Dn25x5 | month-end | monthly EW | none | +84.2% | +205.7% | +45.9% | +73.8% |  | +102.4% |
| Db8x2.Q75x50.Dn30x5 | daily | drift | storm | +59.0% | +157.8% | +30.7% | +52.9% |  | +75.1% |
| Db8x2.Q75x50.Dn30x5 | daily | monthly EW | storm | +62.2% | +155.9% | +31.7% | +50.9% |  | +75.2% |
| Db8x2.Q75x50.Dn30x5 | daily, 3-day confirmation | drift | storm | +63.7% | +186.2% | +32.6% | +36.4% |  | +79.7% |
| Db8x2.Q75x50.Dn30x5 | daily, 3-day confirmation | monthly EW | storm | +66.7% | +182.7% | +32.5% | +36.0% |  | +79.4% |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | drift | storm | +59.0% | +173.9% | +33.3% | +48.2% |  | +78.6% |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | monthly EW | storm | +62.2% | +167.5% | +35.3% | +47.6% |  | +78.1% |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +60.0% | +160.5% | +36.9% | +47.5% |  | +76.2% |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | monthly EW | storm + trend half | +42.5% | +127.3% | +31.4% | +34.3% |  | +58.9% |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | monthly EW | storm + trend out | +24.7% | +92.3% | +27.5% | +21.7% |  | +41.5% |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | monthly EW | trend half | +47.4% | +138.9% | +38.5% | +37.9% |  | +65.7% |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation | monthly EW | none | +72.9% | +194.4% | +49.1% | +55.5% |  | +93.0% |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation, list join | drift | storm | +58.1% | +159.8% | +34.9% | +67.8% |  | +80.2% |
| Db8x2.Q75x50.Dn30x5 | daily, 5-day confirmation, list join | monthly EW | storm | +60.7% | +153.6% | +37.4% | +63.8% |  | +78.9% |
| Db8x2.Q75x50.Dn30x5 | daily, Breakout/Pullback/Ignition events only | drift | storm | +56.8% | +165.8% | +20.6% | +47.8% |  | +72.7% |
| Db8x2.Q75x50.Dn30x5 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +60.0% | +163.4% | +20.2% | +44.0% |  | +71.9% |
| Db8x2.Q75x50.Dn30x5 | month-end | drift | storm | +64.9% | +158.2% | +34.1% | +73.1% |  | +82.6% |
| Db8x2.Q75x50.Dn30x5 | month-end | monthly EW | storm | +67.3% | +145.2% | +36.1% | +68.3% |  | +79.2% |
| Db8x2.Q75x50.Dn30x5 | month-end | monthly EW | storm + trend half | +44.8% | +109.7% | +31.6% | +52.1% |  | +59.6% |
| Db8x2.Q75x50.Dn30x5 | month-end | monthly EW | storm + trend out | +24.8% | +78.7% | +27.2% | +36.9% |  | +41.9% |
| Db8x2.Q75x50.Dn30x5 | month-end | monthly EW | trend half | +48.8% | +122.8% | +39.3% | +56.9% |  | +67.0% |
| Db8x2.Q75x50.Dn30x5 | month-end | monthly EW | none | +76.3% | +175.7% | +48.7% | +79.1% |  | +94.9% |
| Db8x4.Q75x33.Dn30x5 | daily | drift | storm | +63.2% | +157.5% | +30.7% | +49.0% |  | +75.1% |
| Db8x4.Q75x33.Dn30x5 | daily | monthly EW | storm | +66.1% | +155.2% | +31.8% | +45.6% |  | +74.7% |
| Db8x4.Q75x33.Dn30x5 | daily, 3-day confirmation | drift | storm | +62.5% | +186.8% | +31.1% | +36.1% |  | +79.2% |
| Db8x4.Q75x33.Dn30x5 | daily, 3-day confirmation | monthly EW | storm | +65.5% | +182.7% | +31.0% | +35.6% |  | +78.7% |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | drift | storm | +59.0% | +174.0% | +31.8% | +47.0% |  | +77.9% |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | monthly EW | storm | +62.2% | +167.1% | +33.7% | +45.8% |  | +77.2% |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +60.0% | +159.8% | +35.3% | +44.8% |  | +75.0% |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | monthly EW | storm + trend half | +42.5% | +127.0% | +29.8% | +31.8% |  | +57.8% |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | monthly EW | storm + trend out | +24.7% | +92.0% | +25.9% | +18.7% |  | +40.3% |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | monthly EW | trend half | +47.4% | +138.5% | +37.4% | +35.3% |  | +64.7% |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation | monthly EW | none | +72.9% | +194.0% | +48.4% | +53.6% |  | +92.2% |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation, list join | drift | storm | +62.5% | +159.7% | +33.3% | +64.5% |  | +80.0% |
| Db8x4.Q75x33.Dn30x5 | daily, 5-day confirmation, list join | monthly EW | storm | +64.7% | +153.3% | +35.6% | +59.7% |  | +78.3% |
| Db8x4.Q75x33.Dn30x5 | daily, Breakout/Pullback/Ignition events only | drift | storm | +60.0% | +166.4% | +22.1% | +50.7% |  | +74.8% |
| Db8x4.Q75x33.Dn30x5 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +62.9% | +164.1% | +21.9% | +46.8% |  | +74.0% |
| Db8x4.Q75x33.Dn30x5 | month-end | drift | storm | +72.2% | +158.2% | +32.5% | +71.8% |  | +83.7% |
| Db8x4.Q75x33.Dn30x5 | month-end | monthly EW | storm | +73.1% | +145.0% | +34.6% | +66.0% |  | +79.7% |
| Db8x4.Q75x33.Dn30x5 | month-end | monthly EW | storm + trend half | +49.8% | +109.6% | +30.4% | +49.5% |  | +59.8% |
| Db8x4.Q75x33.Dn30x5 | month-end | monthly EW | storm + trend out | +29.2% | +78.5% | +26.2% | +34.3% |  | +42.1% |
| Db8x4.Q75x33.Dn30x5 | month-end | monthly EW | trend half | +54.0% | +123.2% | +38.4% | +54.3% |  | +67.5% |
| Db8x4.Q75x33.Dn30x5 | month-end | monthly EW | none | +82.5% | +176.7% | +47.6% | +76.6% |  | +95.8% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily | drift | storm | +58.0% | +185.3% | +33.3% | +52.0% |  | +82.1% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily | monthly EW | storm | +59.7% | +180.0% | +32.8% | +48.8% |  | +80.3% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 3-day confirmation | drift | storm | +45.4% | +167.0% | +36.1% | +38.0% |  | +71.6% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 3-day confirmation | monthly EW | storm | +47.2% | +163.1% | +33.9% | +37.5% |  | +70.4% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | drift | storm | +42.2% | +165.6% | +40.5% | +48.6% |  | +74.2% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | monthly EW | storm | +45.4% | +163.9% | +41.6% | +47.4% |  | +74.6% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +44.9% | +155.4% | +43.5% | +47.8% |  | +72.9% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | monthly EW | storm + trend half | +28.1% | +124.6% | +36.4% | +33.8% |  | +55.7% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | monthly EW | storm + trend out | +12.4% | +90.2% | +31.3% | +21.0% |  | +38.7% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | monthly EW | trend half | +32.3% | +137.5% | +40.5% | +37.1% |  | +61.9% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | monthly EW | none | +54.6% | +193.6% | +52.7% | +54.7% |  | +88.9% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation, list join | drift | storm | +58.0% | +171.5% | +40.7% | +65.5% |  | +83.9% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation, list join | monthly EW | storm | +59.4% | +166.8% | +42.6% | +60.8% |  | +82.4% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, Breakout/Pullback/Ignition events only | drift | storm | +57.0% | +185.4% | +19.8% | +46.4% |  | +77.1% |
| Db8x4.Q100x50.U75x100.Dn30x5 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +58.1% | +180.3% | +19.5% | +43.1% |  | +75.2% |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | drift | storm | +63.3% | +172.0% | +41.8% | +69.2% |  | +86.6% |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | monthly EW | storm | +63.7% | +163.0% | +42.9% | +63.5% |  | +83.3% |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | monthly EW | storm + trend half | +43.1% | +115.5% | +37.3% | +47.8% |  | +60.9% |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | monthly EW | storm + trend out | +24.6% | +75.7% | +31.8% | +33.2% |  | +41.3% |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | monthly EW | trend half | +47.1% | +131.5% | +44.4% | +52.5% |  | +68.9% |
| Db8x4.Q100x50.U75x100.Dn30x5 | month-end | monthly EW | none | +72.4% | +202.0% | +54.0% | +73.9% |  | +100.6% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily | drift | storm | +53.2% | +143.3% | +34.3% | +58.5% |  | +72.3% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily | monthly EW | storm | +55.0% | +139.2% | +34.4% | +54.4% |  | +70.7% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 3-day confirmation | drift | storm | +38.6% | +148.3% | +36.1% | +44.5% |  | +66.9% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 3-day confirmation | monthly EW | storm | +40.4% | +143.6% | +34.7% | +42.4% |  | +65.3% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | drift | storm | +41.0% | +147.3% | +40.6% | +55.5% |  | +71.1% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | monthly EW | storm | +43.5% | +143.7% | +42.1% | +53.0% |  | +70.6% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +42.6% | +137.9% | +43.8% | +53.4% |  | +69.4% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | monthly EW | storm + trend half | +26.2% | +108.4% | +36.3% | +38.9% |  | +52.4% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | monthly EW | storm + trend out | +10.4% | +77.3% | +30.6% | +25.6% |  | +36.0% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | monthly EW | trend half | +30.1% | +120.3% | +40.4% | +42.4% |  | +58.3% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation | monthly EW | none | +52.1% | +171.1% | +53.2% | +60.6% |  | +84.3% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation, list join | drift | storm | +51.1% | +136.0% | +40.5% | +72.1% |  | +74.9% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, 5-day confirmation, list join | monthly EW | storm | +51.8% | +130.5% | +42.6% | +66.3% |  | +72.8% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, Breakout/Pullback/Ignition events only | drift | storm | +52.0% | +143.1% | +21.1% | +54.6% |  | +67.7% |
| Db10x5.Q100x50.U75x100.Dn30x5 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +52.1% | +139.5% | +21.4% | +48.9% |  | +65.5% |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | drift | storm | +57.3% | +136.4% | +43.4% | +72.8% |  | +77.4% |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | monthly EW | storm | +58.4% | +128.5% | +44.5% | +65.9% |  | +74.3% |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | monthly EW | storm + trend half | +38.5% | +96.8% | +38.6% | +49.9% |  | +55.9% |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | monthly EW | storm + trend out | +20.7% | +68.7% | +32.8% | +35.1% |  | +39.3% |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | monthly EW | trend half | +42.2% | +111.4% | +45.7% | +54.7% |  | +63.5% |
| Db10x5.Q100x50.U75x100.Dn30x5 | month-end | monthly EW | none | +66.5% | +162.5% | +55.6% | +76.5% |  | +90.3% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm [executed one close later] | -28.5% | -20.1% | -23.5% | -24.8% | -19.9% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -29.2% | -20.8% | -20.5% | -21.0% | -19.5% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -29.2% | -21.0% | -20.2% | -20.9% | -19.5% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -25.2% | -21.3% | -20.8% | -22.9% | -23.6% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -26.0% | -21.0% | -22.2% | -23.3% | -25.9% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -28.1% | -21.0% | -23.9% | -23.4% | -25.5% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -29.5% | -21.0% | -23.4% | -23.3% | -21.2% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -28.5% | -20.9% | -23.0% | -23.3% | -21.2% |
| G15.Q75.G67 | storm + trend half | -28.1% | -16.2% | -22.0% | -19.1% | -18.5% |
| G15.Q75.G67 | storm + trend out | -28.5% | -11.5% | -22.0% | -15.2% | -16.6% |
| G15.Q75.G67 | trend half | -30.0% | -22.8% | -30.5% | -19.9% | -18.5% |
| G15.Q75.G67 | none | -32.2% | -33.2% | -35.3% | -24.4% | -20.7% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -21.6% | -13.0% | -20.8% | -15.6% | -14.4% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -23.3% | -15.5% | -22.0% | -17.9% | -18.3% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -21.6% | -13.0% | -26.2% | -15.6% | -14.4% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -25.4% | -18.3% | -18.8% | -17.9% | -13.2% |
| G15.Q75.G67 | storm, V-shape 2x all | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm + V 1x all | -28.4% | -20.2% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm + V 2x top-quartile | -28.4% | -20.2% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm + V 2x all | -28.4% | -20.6% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm + V 3x top-quartile | -28.4% | -20.2% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -28.4% | -20.6% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm + V stop-sized all | -28.4% | -20.6% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm + V 2x all, index exit | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm, 2x in V windows | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | -28.4% | -20.8% | -22.0% | -22.9% | -20.7% |
| Db8x4.Q75x50.Dn30x5 | storm | -25.9% | -23.2% | -26.1% | -23.7% | -24.9% |
| Db8x4.Q75x50.Dn30x5 | storm [executed one close later] | -27.7% | -21.6% | -27.5% | -25.4% | -24.0% |
| Db8x4.Q75x50.Dn30x5 | storm + trend half | -27.9% | -18.9% | -26.1% | -20.1% | -22.8% |
| Db8x4.Q75x50.Dn30x5 | storm + trend out | -30.6% | -14.7% | -26.1% | -16.5% | -20.9% |
| Db8x4.Q75x50.Dn30x5 | trend half | -29.1% | -24.4% | -30.6% | -20.9% | -22.8% |
| Db8x4.Q75x50.Dn30x5 | none | -28.4% | -33.7% | -33.8% | -25.1% | -24.9% |
| Db8x4.Q75x50.Dn30x3 | storm | -25.9% | -23.2% | -25.5% | -24.1% | -25.8% |
| Db8x4.Q75x50.Dn30x3 | storm [executed one close later] | -27.7% | -21.6% | -26.1% | -25.7% | -24.8% |
| Db8x4.Q75x50.Dn30x3 | storm + trend half | -27.9% | -18.9% | -25.5% | -20.5% | -23.6% |
| Db8x4.Q75x50.Dn30x3 | storm + trend out | -30.6% | -14.7% | -25.5% | -17.0% | -21.8% |
| Db8x4.Q75x50.Dn30x3 | trend half | -29.1% | -24.4% | -29.8% | -21.2% | -23.6% |
| Db8x4.Q75x50.Dn30x3 | none | -28.4% | -33.7% | -32.7% | -25.4% | -25.8% |
| Db8x4.Q75x50.Dn25x5 | storm | -26.0% | -23.1% | -26.5% | -23.6% | -22.1% |
| Db8x4.Q75x50.Dn25x5 | storm [executed one close later] | -27.7% | -21.5% | -27.9% | -25.5% | -20.7% |
| Db8x4.Q75x50.Dn25x5 | storm + trend half | -28.0% | -19.0% | -26.5% | -20.0% | -19.6% |
| Db8x4.Q75x50.Dn25x5 | storm + trend out | -30.7% | -14.9% | -26.5% | -16.4% | -18.2% |
| Db8x4.Q75x50.Dn25x5 | trend half | -29.2% | -24.3% | -31.1% | -20.9% | -19.6% |
| Db8x4.Q75x50.Dn25x5 | none | -28.5% | -33.4% | -34.4% | -25.3% | -22.1% |
| Db8x2.Q75x50.Dn30x5 | storm | -26.2% | -23.2% | -25.5% | -23.7% | -25.8% |
| Db8x2.Q75x50.Dn30x5 | storm [executed one close later] | -27.7% | -21.6% | -26.1% | -25.4% | -24.8% |
| Db8x2.Q75x50.Dn30x5 | storm + trend half | -28.0% | -18.9% | -25.5% | -20.1% | -23.6% |
| Db8x2.Q75x50.Dn30x5 | storm + trend out | -30.5% | -14.7% | -25.5% | -16.5% | -21.8% |
| Db8x2.Q75x50.Dn30x5 | trend half | -29.2% | -24.4% | -29.8% | -20.9% | -23.6% |
| Db8x2.Q75x50.Dn30x5 | none | -28.7% | -33.7% | -32.7% | -25.1% | -25.8% |
| Db8x4.Q75x33.Dn30x5 | storm | -25.9% | -23.2% | -23.8% | -23.7% | -24.9% |
| Db8x4.Q75x33.Dn30x5 | storm [executed one close later] | -27.7% | -21.6% | -25.0% | -25.4% | -24.0% |
| Db8x4.Q75x33.Dn30x5 | storm + trend half | -27.9% | -18.9% | -23.8% | -20.1% | -22.8% |
| Db8x4.Q75x33.Dn30x5 | storm + trend out | -30.6% | -14.7% | -23.8% | -16.5% | -20.9% |
| Db8x4.Q75x33.Dn30x5 | trend half | -29.1% | -24.4% | -28.4% | -20.9% | -22.8% |
| Db8x4.Q75x33.Dn30x5 | none | -28.4% | -33.7% | -32.1% | -25.1% | -24.9% |
| Db8x4.Q100x50.U75x100.Dn30x5 | storm | -24.2% | -21.0% | -23.6% | -23.0% | -23.7% |
| Db8x4.Q100x50.U75x100.Dn30x5 | storm [executed one close later] | -25.5% | -19.4% | -24.0% | -24.9% | -22.3% |
| Db8x4.Q100x50.U75x100.Dn30x5 | storm + trend half | -27.3% | -18.0% | -23.6% | -19.3% | -21.3% |
| Db8x4.Q100x50.U75x100.Dn30x5 | storm + trend out | -31.1% | -15.1% | -23.6% | -15.5% | -19.4% |
| Db8x4.Q100x50.U75x100.Dn30x5 | trend half | -28.6% | -24.3% | -30.8% | -20.2% | -21.3% |
| Db8x4.Q100x50.U75x100.Dn30x5 | none | -26.9% | -33.1% | -36.8% | -24.8% | -23.7% |
| Db10x5.Q100x50.U75x100.Dn30x5 | storm | -23.5% | -23.4% | -23.0% | -22.8% | -23.7% |
| Db10x5.Q100x50.U75x100.Dn30x5 | storm [executed one close later] | -24.4% | -21.8% | -23.3% | -24.9% | -22.3% |
| Db10x5.Q100x50.U75x100.Dn30x5 | storm + trend half | -26.1% | -19.5% | -23.0% | -19.2% | -21.3% |
| Db10x5.Q100x50.U75x100.Dn30x5 | storm + trend out | -29.5% | -15.7% | -23.0% | -15.6% | -19.4% |
| Db10x5.Q100x50.U75x100.Dn30x5 | trend half | -27.9% | -25.7% | -31.0% | -20.1% | -21.3% |
| Db10x5.Q100x50.U75x100.Dn30x5 | none | -27.1% | -35.1% | -36.8% | -24.6% | -23.7% |
| exposure: storm (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.4% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 63; median capture 26%, median share of time held 36%, median round trips 5, median re-buy price vs the previous exit +28.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 3 | 17% | +14479% | +246% | 25% | -76% | +1% | +118% | +2926% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 5 | 27% | +6125% | +56% | 11% | -48% | -16% | +67% | +35% |
| 6857.T | 2012-06-29 → 2026-11-18 | 14.4 | 4 | 14% | +5241% | +107% | 18% | -59% | -16% | +82% | +159% |
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 6 | 53% | +4705% | +828% | 58% | -30% | +5% | +227% | +16% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 11 | 31% | +3999% | -3% | -1% | -59% | -27% | +45% | +17% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 6 | 35% | +3634% | +145% | 25% | -66% | -15% | +120% | +53% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 4 | 49% | +2985% | +523% | 53% | -46% | -9% | +240% | +27% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 4 | 17% | +2385% | -35% | -13% | -65% | -21% | +5% | +358% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 36% | +2351% | +14% | 4% | -69% | -27% | +37% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| TDG | 2012-08-22 → 2024-11-27 | 12.3 | 3 | 31% | +1898% | +120% | 26% | -63% | -6% | +127% | +326% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 7% | +1825% | -11% | -4% | -61% | -5% | -0% | +54% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 46% | +1819% | +88% | 21% | -77% | -20% | +71% | +22% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 57% | +1578% | +245% | 44% | -51% | -14% | +112% | +12% |
| SHOP.TO | 2017-08-25 → 2026-12-31 | 9.3 | 9 | 32% | +1550% | +3% | 1% | -85% | -23% | +22% | +21% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 33% | +1506% | +90% | 23% | -33% | -7% | +76% | +9% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 49% | +1456% | +179% | 37% | -48% | -23% | +105% | +26% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 54% | +1437% | +1249% | 95% | -64% | -10% | +753% | -0% |
| 196170.KQ | 2020-04-08 → 2025-10-22 | 5.5 | 3 | 16% | +1431% | +233% | 44% | -81% | -10% | +284% | +133% |
| HEI | 2012-12-12 → 2024-12-24 | 12.0 | 3 | 10% | +1370% | +15% | 5% | -58% | -9% | +23% | +341% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| URI | 2012-12-24 → 2024-06-17 | 11.5 | 6 | 24% | +1303% | +81% | 22% | -64% | -10% | +55% | +17% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 11 | 42% | +1265% | +104% | 27% | -53% | -11% | +59% | +20% |
| DPLM.L | 2012-02-01 → 2026-11-19 | 14.8 | 15 | 45% | +1252% | +20% | 7% | -48% | -19% | +25% | +15% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 8 | 49% | +1184% | +142% | 35% | -34% | -13% | +97% | +19% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 70; median capture 32%, median share of time held 46%, median round trips 6, median re-buy price vs the previous exit +22.3% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 4 | 19% | +14479% | +274% | 26% | -76% | +1% | +118% | +50% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 5 | 27% | +6125% | +56% | 11% | -48% | -16% | +67% | +35% |
| 6857.T | 2012-06-29 → 2026-11-18 | 14.4 | 4 | 14% | +5241% | +107% | 18% | -59% | -16% | +82% | +159% |
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 10 | 74% | +4705% | +1333% | 69% | -30% | -19% | +227% | +13% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 13 | 35% | +3999% | -9% | -3% | -59% | -27% | +45% | +16% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 7 | 42% | +3634% | +194% | 30% | -66% | -15% | +120% | +30% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 5 | 57% | +2985% | +723% | 61% | -46% | -9% | +240% | +24% |
| PANW | 2014-02-07 → 2026-11-12 | 12.8 | 12 | 47% | +2844% | +98% | 20% | -48% | -23% | +105% | +25% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 6 | 31% | +2385% | -7% | -2% | -65% | -16% | +19% | +68% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 16 | 41% | +2351% | +29% | 8% | -69% | -27% | +37% | +14% |
| MPWR | 2015-11-03 → 2026-07-22 | 10.7 | 9 | 63% | +2341% | +432% | 52% | -52% | -19% | +122% | +21% |
| TDG | 2012-08-22 → 2025-08-21 | 13.0 | 7 | 49% | +2128% | +143% | 29% | -63% | -13% | +127% | +30% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| HEI | 2012-12-12 → 2026-12-31 | 14.1 | 10 | 46% | +1952% | +294% | 45% | -58% | -14% | +147% | +15% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 7% | +1825% | -11% | -4% | -61% | -5% | -0% | +54% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 46% | +1819% | +88% | 21% | -77% | -20% | +71% | +22% |
| KLAC | 2017-12-22 → 2026-07-30 | 8.6 | 11 | 58% | +1771% | +154% | 32% | -44% | -15% | +109% | +18% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 57% | +1578% | +245% | 44% | -51% | -14% | +112% | +12% |
| ASML.AS | 2012-02-14 → 2024-07-30 | 12.5 | 7 | 35% | +1577% | +128% | 29% | -56% | -4% | +116% | +26% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 8 | 32% | +1555% | +201% | 39% | -64% | -10% | +63% | +17% |
| SHOP.TO | 2017-08-25 → 2026-12-31 | 9.3 | 9 | 32% | +1550% | +3% | 1% | -85% | -23% | +22% | +21% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 7 | 69% | +1506% | +497% | 64% | -33% | -11% | +166% | +18% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 54% | +1437% | +1249% | 95% | -64% | -10% | +753% | -0% |
| 196170.KQ | 2020-04-08 → 2025-12-11 | 5.7 | 4 | 18% | +1397% | +182% | 38% | -81% | -15% | +284% | +42% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 14 | 52% | +1265% | +133% | 32% | -53% | -11% | +59% | +18% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 75; median capture 43%, median share of time held 51%, median round trips 3, median re-buy price vs the previous exit +66.3% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -11%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 4 | 43% | +14479% | +3250% | 70% | -76% | +1% | +770% | +15% |
| 042700.KS | 2014-04-01 → 2026-06-11 | 12.2 | 3 | 24% | +9748% | +246% | 27% | -70% | -30% | +166% | +610% |
| AVGO | 2014-10-20 → 2026-12-31 | 12.2 | 2 | 46% | +6530% | +619% | 47% | -48% | +129% | +214% | +822% |
| 2382.HK | 2012-03-02 → 2022-03-31 | 10.1 | 3 | 78% | +5239% | +1516% | 70% | -64% | -44% | +773% | +90% |
| 6857.T | 2012-06-29 → 2026-12-31 | 14.5 | 3 | 29% | +5138% | +313% | 36% | -59% | -16% | +174% | +275% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 64% | +4069% | +1113% | 67% | -52% | -27% | +574% | +100% |
| AXON | 2013-08-20 → 2026-05-29 | 12.8 | 7 | 61% | +4028% | +77% | 15% | -60% | -44% | +114% | +70% |
| NVDA | 2017-05-16 → 2026-12-31 | 9.6 | 3 | 73% | +3894% | +305% | 38% | -66% | -2% | +210% | +214% |
| CSU.TO | 2012-01-24 → 2025-10-31 | 13.8 | 4 | 81% | +3464% | +1807% | 83% | -34% | +8% | +819% | +28% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 2 | 19% | +2893% | +139% | 26% | -54% | +22% | +96% | +1154% |
| NVMI.TA | 2016-05-11 → 2026-12-31 | 10.6 | 3 | 68% | +2405% | +126% | 25% | -54% | -9% | +139% | +234% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 3 | 28% | +2385% | -11% | -4% | -65% | -16% | +5% | +429% |
| SMCI | 2014-06-11 → 2025-10-29 | 11.4 | 3 | 41% | +2226% | +389% | 50% | -85% | +10% | +158% | +150% |
| TDG | 2012-08-22 → 2025-11-28 | 13.3 | 3 | 51% | +2225% | +149% | 29% | -63% | -11% | +157% | +208% |
| MELI | 2012-03-23 → 2025-11-28 | 13.7 | 10 | 67% | +2089% | +297% | 45% | -69% | -23% | +325% | +14% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 2 | 63% | +1997% | +621% | 65% | -53% | -9% | +694% | +191% |
| LOTB.BR | 2013-08-20 → 2026-12-31 | 13.4 | 4 | 47% | +1944% | +297% | 46% | -38% | +37% | +53% | +63% |
| ODFL | 2012-10-19 → 2023-12-12 | 11.1 | 3 | 55% | +1840% | +518% | 61% | -38% | +23% | +140% | +103% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 9 | 59% | +1819% | +208% | 38% | -77% | -15% | +153% | +20% |
| URI | 2012-12-24 → 2025-11-14 | 12.9 | 3 | 46% | +1815% | +164% | 33% | -64% | -10% | +120% | +170% |
| PANW | 2014-02-07 → 2025-11-26 | 11.8 | 7 | 76% | +1591% | +321% | 51% | -48% | -34% | +204% | +26% |
| HEI | 2012-12-12 → 2026-03-31 | 13.3 | 5 | 31% | +1582% | +48% | 14% | -58% | -22% | +65% | +93% |
| SHOP.TO | 2017-08-25 → 2026-12-31 | 9.3 | 4 | 65% | +1550% | +276% | 47% | -85% | -8% | +234% | +19% |
| FTAI | 2019-11-05 → 2026-11-30 | 7.1 | 2 | 32% | +1523% | -28% | -12% | -73% | -34% | +9% | +2151% |
| NOW | 2014-01-14 → 2025-10-31 | 11.8 | 6 | 76% | +1495% | +576% | 69% | -51% | -14% | +502% | +14% |
| TSLA | 2014-02-13 → 2023-02-28 | 9.0 | 3 | 45% | +1446% | -20% | -8% | -74% | -12% | -4% | +521% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 3 | 86% | +1437% | +855% | 83% | -64% | -10% | +996% | +30% |
| 196170.KQ | 2020-02-07 → 2025-10-22 | 5.7 | 3 | 37% | +1382% | +96% | 25% | -81% | -10% | +126% | +238% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 93% | +1331% | +650% | 76% | -48% | -14% | +663% | +39% |
| DPLM.L | 2012-02-01 → 2026-12-31 | 14.9 | 14 | 48% | +1310% | +32% | 10% | -48% | -19% | +47% | +16% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 69; median capture 38%, median share of time held 50%, median round trips 3, median re-buy price vs the previous exit +51.5% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -11%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 3 | 25% | +14479% | +380% | 31% | -76% | +1% | +203% | +1437% |
| AVGO | 2014-10-20 → 2026-12-31 | 12.2 | 2 | 42% | +6530% | +380% | 37% | -48% | +53% | +214% | +1282% |
| 2382.HK | 2012-03-02 → 2022-03-31 | 10.1 | 3 | 78% | +5239% | +1516% | 70% | -64% | -44% | +773% | +90% |
| 6857.T | 2012-06-29 → 2026-12-31 | 14.5 | 3 | 16% | +5138% | +127% | 21% | -59% | -16% | +81% | +476% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 63% | +4069% | +937% | 63% | -52% | -27% | +406% | +25% |
| CSU.TO | 2012-01-24 → 2025-10-31 | 13.8 | 4 | 81% | +3464% | +1807% | 83% | -34% | +8% | +819% | +28% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 2 | 19% | +2893% | +139% | 26% | -54% | +22% | +96% | +1154% |
| NVDA | 2017-12-27 → 2026-12-31 | 9.0 | 3 | 67% | +2664% | +174% | 30% | -66% | -8% | +179% | +220% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 3 | 28% | +2385% | -11% | -4% | -65% | -16% | +5% | +429% |
| AXON | 2014-01-14 → 2026-05-29 | 12.4 | 8 | 54% | +2383% | -45% | -19% | -60% | -44% | +114% | +72% |
| SMCI | 2014-06-11 → 2025-10-29 | 11.4 | 3 | 41% | +2226% | +389% | 50% | -85% | +10% | +158% | +150% |
| TDG | 2012-08-22 → 2025-11-28 | 13.3 | 3 | 39% | +2225% | +119% | 25% | -63% | -9% | +157% | +379% |
| MELI | 2012-03-23 → 2025-11-28 | 13.7 | 10 | 67% | +2089% | +297% | 45% | -69% | -23% | +325% | +14% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 2 | 63% | +1997% | +621% | 65% | -53% | -9% | +694% | +191% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 9 | 50% | +1819% | +148% | 31% | -77% | -20% | +153% | +16% |
| ODFL | 2012-10-19 → 2023-06-30 | 10.7 | 2 | 33% | +1773% | +148% | 31% | -38% | +18% | +110% | +654% |
| HEI | 2012-12-12 → 2026-03-31 | 13.3 | 5 | 21% | +1582% | -3% | -1% | -58% | -22% | +23% | +90% |
| SHOP.TO | 2017-08-25 → 2026-12-31 | 9.3 | 5 | 60% | +1550% | +186% | 38% | -85% | -8% | +114% | +25% |
| FTAI | 2019-11-05 → 2026-11-30 | 7.1 | 2 | 32% | +1523% | -28% | -12% | -73% | -34% | +9% | +2151% |
| URI | 2012-12-24 → 2024-12-31 | 12.0 | 7 | 26% | +1503% | +78% | 21% | -64% | -10% | +55% | +16% |
| NOW | 2014-01-14 → 2025-10-31 | 11.8 | 6 | 76% | +1495% | +576% | 69% | -51% | -14% | +502% | +14% |
| TSLA | 2014-02-13 → 2023-02-28 | 9.0 | 3 | 45% | +1446% | -20% | -8% | -74% | -12% | -4% | +521% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 8 | 62% | +1443% | +229% | 44% | -48% | -34% | +130% | +25% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 71% | +1437% | +517% | 67% | -64% | -10% | +290% | +55% |
| 196170.KQ | 2020-02-07 → 2025-10-22 | 5.7 | 3 | 37% | +1382% | +96% | 25% | -81% | -10% | +126% | +238% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 93% | +1331% | +650% | 76% | -48% | -14% | +663% | +39% |
| DPLM.L | 2012-02-01 → 2026-12-31 | 14.9 | 14 | 48% | +1310% | +32% | 10% | -48% | -19% | +47% | +16% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 70% | +1303% | +567% | 72% | -58% | -16% | +173% | +22% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 8 | 50% | +1265% | +250% | 48% | -53% | -7% | +134% | +18% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 2 | 75% | +1184% | +523% | 72% | -34% | +34% | +365% | +106% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 65; median capture 29%, median share of time held 38%, median round trips 5, median re-buy price vs the previous exit +33.2% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -12%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 3 | 22% | +14479% | +467% | 35% | -76% | +1% | +257% | +1430% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 57% | +9097% | +1129% | 55% | -64% | -11% | +382% | +35% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 3 | 31% | +6125% | +162% | 23% | -48% | -12% | +234% | +853% |
| 6857.T | 2012-06-29 → 2026-12-31 | 14.5 | 4 | 15% | +5138% | +103% | 18% | -59% | -16% | +82% | +159% |
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 5 | 54% | +4705% | +976% | 61% | -30% | +5% | +429% | +49% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 12 | 38% | +3999% | +4% | 1% | -59% | -27% | +47% | +17% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 6 | 47% | +3634% | +48% | 11% | -66% | -27% | +125% | +50% |
| FIX | 2020-10-13 → 2026-08-31 | 5.9 | 3 | 55% | +2715% | +665% | 61% | -46% | -9% | +210% | +109% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 4 | 17% | +2385% | -35% | -13% | -65% | -21% | +5% | +358% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 37% | +2351% | +9% | 3% | -69% | -27% | +37% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 22% | +2059% | -36% | -14% | -73% | -34% | +34% | +1100% |
| TDG | 2012-08-22 → 2024-11-27 | 12.3 | 3 | 31% | +1898% | +120% | 26% | -63% | -6% | +127% | +326% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 46% | +1819% | +88% | 21% | -77% | -20% | +71% | +22% |
| TSLA | 2014-02-13 → 2022-10-31 | 8.7 | 3 | 33% | +1610% | +4% | 1% | -61% | -5% | +13% | +507% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +248% | 44% | -51% | -14% | +112% | +12% |
| SHOP.TO | 2017-08-25 → 2026-12-31 | 9.3 | 7 | 50% | +1550% | +695% | 74% | -85% | -23% | +532% | +19% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 34% | +1506% | +84% | 22% | -33% | -7% | +76% | +9% |
| ODFL | 2012-10-19 → 2023-05-09 | 10.6 | 2 | 26% | +1479% | +135% | 31% | -38% | -0% | +136% | +571% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 51% | +1456% | +199% | 40% | -48% | -23% | +105% | +26% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 59% | +1437% | +712% | 77% | -64% | -10% | +413% | +22% |
| 196170.KQ | 2020-02-07 → 2025-10-22 | 5.7 | 3 | 37% | +1382% | +96% | 25% | -81% | -10% | +126% | +238% |
| HEI | 2012-12-12 → 2024-12-24 | 12.0 | 3 | 10% | +1370% | +15% | 5% | -58% | -9% | +23% | +341% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 84% | +1331% | +340% | 56% | -48% | -14% | +328% | +50% |
| URI | 2012-12-24 → 2024-06-17 | 11.5 | 6 | 24% | +1303% | +81% | 22% | -64% | -10% | +55% | +17% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 9 | 46% | +1303% | +392% | 60% | -58% | -16% | +159% | +14% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 8 | 46% | +1265% | +247% | 48% | -53% | -7% | +133% | +18% |
| DPLM.L | 2012-02-01 → 2026-11-19 | 14.8 | 15 | 46% | +1252% | +15% | 5% | -48% | -19% | +25% | +16% |
| SMCI | 2014-06-11 → 2024-10-31 | 10.4 | 3 | 24% | +1185% | +213% | 45% | -75% | -4% | +158% | +125% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 7 | 52% | +1184% | +173% | 39% | -34% | -13% | +139% | +19% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 65; median capture 29%, median share of time held 38%, median round trips 5, median re-buy price vs the previous exit +35.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 3 | 22% | +14479% | +494% | 36% | -76% | +1% | +274% | +1428% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 56% | +9097% | +1146% | 56% | -64% | -11% | +389% | +35% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 3 | 31% | +6125% | +162% | 23% | -48% | -12% | +234% | +853% |
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 5 | 54% | +4705% | +976% | 61% | -30% | +5% | +429% | +49% |
| 6857.T | 2012-06-29 → 2026-11-20 | 14.4 | 4 | 14% | +4658% | +84% | 16% | -59% | -19% | +82% | +159% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 12 | 38% | +3999% | +4% | 1% | -59% | -27% | +47% | +17% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 6 | 45% | +3634% | +91% | 18% | -66% | -15% | +125% | +50% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 22% | +3042% | +665% | 59% | -72% | +27% | +158% | +125% |
| FIX | 2020-10-13 → 2026-08-31 | 5.9 | 3 | 55% | +2715% | +665% | 61% | -46% | -9% | +210% | +109% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 4 | 17% | +2385% | -35% | -13% | -65% | -21% | +5% | +358% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 37% | +2351% | +9% | 3% | -69% | -27% | +37% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| TDG | 2012-08-22 → 2024-11-27 | 12.3 | 3 | 31% | +1898% | +120% | 26% | -63% | -6% | +127% | +326% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 46% | +1819% | +88% | 21% | -77% | -20% | +71% | +22% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 29% | +1738% | +12% | 4% | -61% | -5% | +13% | +507% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +248% | 44% | -51% | -14% | +112% | +12% |
| SHOP.TO | 2017-08-25 → 2026-12-31 | 9.3 | 7 | 50% | +1550% | +695% | 74% | -85% | -23% | +532% | +19% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 34% | +1506% | +84% | 22% | -33% | -7% | +76% | +9% |
| ODFL | 2012-10-19 → 2023-05-09 | 10.6 | 2 | 26% | +1479% | +135% | 31% | -38% | -0% | +136% | +571% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 51% | +1456% | +199% | 40% | -48% | -23% | +105% | +26% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 59% | +1437% | +715% | 77% | -64% | -10% | +415% | +22% |
| 196170.KQ | 2020-02-07 → 2025-10-22 | 5.7 | 4 | 23% | +1382% | +61% | 18% | -81% | -39% | +204% | +58% |
| HEI | 2012-12-12 → 2024-12-24 | 12.0 | 3 | 10% | +1370% | +15% | 5% | -58% | -9% | +23% | +341% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 84% | +1331% | +351% | 57% | -48% | -14% | +339% | +50% |
| URI | 2012-12-24 → 2024-06-17 | 11.5 | 6 | 24% | +1303% | +81% | 22% | -64% | -10% | +55% | +17% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 9 | 46% | +1303% | +392% | 60% | -58% | -16% | +159% | +14% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 8 | 46% | +1265% | +247% | 48% | -53% | -7% | +133% | +18% |
| DPLM.L | 2012-02-01 → 2026-11-19 | 14.8 | 15 | 46% | +1252% | +15% | 5% | -48% | -19% | +25% | +16% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 7 | 52% | +1184% | +173% | 39% | -34% | -13% | +139% | +19% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 66; median capture 29%, median share of time held 38%, median round trips 5, median re-buy price vs the previous exit +36.0% (100% of re-entries above the exit price), median worst stock drawdown in the span -53% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 6 | 35% | +14479% | +2127% | 62% | -76% | -20% | +660% | +15% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 53% | +9097% | +936% | 52% | -64% | -11% | +307% | +35% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 3 | 31% | +6125% | +162% | 23% | -48% | -12% | +234% | +853% |
| NVDA | 2017-05-16 → 2026-11-05 | 9.5 | 6 | 49% | +5296% | +252% | 32% | -66% | -15% | +187% | +48% |
| CSU.TO | 2012-01-24 → 2025-07-23 | 13.5 | 5 | 54% | +4705% | +976% | 61% | -30% | +5% | +429% | +49% |
| 6857.T | 2012-06-29 → 2026-11-20 | 14.4 | 4 | 14% | +4658% | +84% | 16% | -59% | -19% | +82% | +159% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 48% | +4069% | +362% | 41% | -52% | -27% | +201% | +33% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 13 | 35% | +3999% | -35% | -12% | -59% | -27% | +45% | +17% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 22% | +3042% | +665% | 59% | -72% | +27% | +158% | +125% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 3 | 55% | +2985% | +738% | 62% | -46% | -9% | +240% | +109% |
| AMD | 2018-06-15 → 2026-11-25 | 8.4 | 4 | 17% | +2385% | -35% | -13% | -65% | -21% | +5% | +358% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 37% | +2351% | +15% | 4% | -69% | -27% | +37% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| TDG | 2012-08-22 → 2024-11-27 | 12.3 | 3 | 31% | +1898% | +120% | 26% | -63% | -6% | +127% | +326% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 11 | 49% | +1819% | +74% | 19% | -77% | -20% | +71% | +23% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 29% | +1738% | +12% | 4% | -61% | -5% | +13% | +507% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 57% | +1578% | +245% | 44% | -51% | -14% | +112% | +12% |
| SHOP.TO | 2017-08-25 → 2026-12-31 | 9.3 | 6 | 55% | +1550% | +945% | 84% | -85% | -23% | +884% | +18% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 34% | +1506% | +84% | 22% | -33% | -7% | +76% | +9% |
| ODFL | 2012-10-19 → 2023-05-09 | 10.6 | 2 | 26% | +1479% | +121% | 29% | -38% | -6% | +136% | +613% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 52% | +1456% | +171% | 36% | -48% | -23% | +98% | +26% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 59% | +1437% | +715% | 77% | -64% | -10% | +415% | +22% |
| 196170.KQ | 2020-02-07 → 2025-10-22 | 5.7 | 4 | 23% | +1382% | +61% | 18% | -81% | -39% | +204% | +58% |
| HEI | 2012-12-12 → 2024-12-24 | 12.0 | 3 | 10% | +1370% | +15% | 5% | -58% | -9% | +23% | +341% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 75% | +1331% | +418% | 62% | -48% | -14% | +404% | +45% |
| URI | 2012-12-24 → 2024-06-17 | 11.5 | 4 | 25% | +1303% | +119% | 30% | -64% | -10% | +101% | +67% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 9 | 44% | +1303% | +361% | 58% | -58% | -16% | +143% | +13% |
| REA.AX | 2012-02-06 → 2025-04-30 | 13.2 | 9 | 45% | +1265% | +236% | 46% | -53% | -11% | +153% | +15% |
| DPLM.L | 2012-02-01 → 2026-11-19 | 14.8 | 15 | 45% | +1252% | +20% | 7% | -48% | -19% | +25% | +15% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 7 | 52% | +1184% | +173% | 39% | -34% | -13% | +139% | +19% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 35, 2013: 55, 2014: 57, 2015: 78, 2016: 72, 2017: 77, 2018: 85, 2019: 80, 2020: 75, 2021: 95, 2022: 96, 2023: 59, 2024: 75, 2025: 94, 2026: 94. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AXON | 2013-07-31 | 2026-04-30 | 90 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| MPWR | 2014-11-28 | 2025-01-31 | 88 | 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| NVDA | 2017-04-28 | 2026-11-30 | 87 | 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026 |
| ANET | 2017-07-31 | 2026-12-31 | 82 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| TDG | 2012-11-30 | 2025-10-31 | 81 | 2012, 2013, 2014, 2015, 2016, 2017, 2019, 2020, 2024, 2025 |
| CSU.TO | 2012-11-30 | 2025-09-30 | 81 | 2012, 2013, 2014, 2015, 2016, 2017, 2020, 2021, 2024, 2025 |
| 2382.HK | 2014-04-30 | 2022-02-28 | 75 | 2014, 2015, 2016, 2017, 2018, 2019, 2021, 2022 |
| MELI | 2017-07-31 | 2025-10-31 | 73 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| URI | 2012-11-30 | 2025-09-30 | 73 | 2012, 2013, 2014, 2015, 2018, 2022, 2023, 2024, 2025 |
| AMZN | 2012-11-30 | 2021-06-30 | 72 | 2012, 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| DXCM | 2014-02-28 | 2022-03-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| NFLX | 2014-04-30 | 2020-01-31 | 70 | 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| LOTB.BR | 2013-06-28 | 2025-03-31 | 70 | 2013, 2015, 2016, 2017, 2021, 2022, 2023, 2024, 2025 |
| SHOP.TO | 2017-12-29 | 2026-06-30 | 69 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| ADBE | 2016-05-31 | 2021-12-31 | 68 | 2016, 2017, 2018, 2019, 2020, 2021 |
| AVGO | 2014-11-28 | 2026-12-31 | 67 | 2014, 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| PANW | 2015-06-30 | 2025-08-29 | 66 | 2015, 2016, 2019, 2020, 2022, 2023, 2024, 2025 |
| GMAB.CO | 2014-01-31 | 2022-03-31 | 65 | 2014, 2015, 2016, 2017, 2018, 2020, 2021, 2022 |
| NVMI.TA | 2017-10-31 | 2026-12-31 | 64 | 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026 |
| 6920.T | 2017-06-30 | 2023-02-28 | 64 | 2017, 2018, 2019, 2020, 2021, 2022, 2023 |
| DOL.TO | 2012-12-31 | 2026-04-30 | 63 | 2012, 2013, 2014, 2016, 2017, 2018, 2023, 2024, 2025, 2026 |
| CPRT | 2017-05-31 | 2024-11-29 | 63 | 2017, 2018, 2019, 2020, 2021, 2023, 2024 |
| NOW | 2015-04-30 | 2025-09-30 | 62 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| VEEV | 2017-02-28 | 2022-02-28 | 61 | 2017, 2018, 2019, 2020, 2021, 2022 |
| FTNT | 2012-11-30 | 2023-10-31 | 61 | 2012, 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2023 |
| EVO.ST | 2017-10-31 | 2022-08-31 | 59 | 2017, 2018, 2019, 2020, 2021, 2022 |
| NEM.DE | 2015-08-31 | 2021-01-29 | 57 | 2015, 2016, 2017, 2018, 2019, 2020, 2021 |
| META | 2015-01-30 | 2026-02-27 | 56 | 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| 7453.T | 2014-12-31 | 2026-12-31 | 56 | 2014, 2015, 2016, 2017, 2024, 2025, 2026 |
| MC.PA | 2018-03-30 | 2023-08-31 | 54 | 2018, 2019, 2020, 2021, 2022, 2023 |
| ERF.PA | 2012-11-30 | 2022-05-31 | 53 | 2012, 2013, 2014, 2017, 2018, 2021, 2022 |
| TSLA | 2013-11-29 | 2023-01-31 | 53 | 2013, 2014, 2015, 2016, 2020, 2021, 2022, 2023 |
| KLAC | 2012-11-30 | 2026-05-29 | 53 | 2012, 2017, 2018, 2020, 2021, 2022, 2023, 2026 |
| PME.AX | 2021-04-30 | 2026-04-30 | 52 | 2021, 2022, 2023, 2024, 2025, 2026 |
| REGN | 2012-11-30 | 2024-03-29 | 52 | 2012, 2013, 2014, 2015, 2016, 2023, 2024 |
| ALL.AX | 2015-04-30 | 2025-10-31 | 52 | 2015, 2016, 2017, 2018, 2019, 2025 |
| 0700.HK | 2014-12-31 | 2019-03-29 | 52 | 2014, 2015, 2016, 2017, 2018, 2019 |
| BKNG | 2012-11-30 | 2025-11-28 | 50 | 2012, 2013, 2014, 2015, 2024, 2025 |
| BEIJ-B.ST | 2018-10-31 | 2022-10-31 | 49 | 2018, 2019, 2020, 2021, 2022 |
| ODFL | 2012-11-30 | 2023-10-31 | 49 | 2012, 2013, 2014, 2015, 2019, 2020, 2022, 2023 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 20, 2013: 34, 2014: 41, 2015: 62, 2016: 58, 2017: 53, 2018: 54, 2019: 57, 2020: 51, 2021: 66, 2022: 65, 2023: 31, 2024: 44, 2025: 60, 2026: 66. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| CSU.TO | 2012-11-30 | 2025-09-30 | 81 | 2012, 2013, 2014, 2015, 2016, 2017, 2020, 2021, 2024, 2025 |
| 2382.HK | 2014-04-30 | 2022-02-28 | 75 | 2014, 2015, 2016, 2017, 2018, 2019, 2021, 2022 |
| AXON | 2014-11-28 | 2026-04-30 | 74 | 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| MELI | 2017-07-31 | 2025-10-31 | 73 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| AMZN | 2012-11-30 | 2021-06-30 | 72 | 2012, 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| DXCM | 2014-02-28 | 2022-03-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| NFLX | 2014-04-30 | 2020-01-31 | 70 | 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| NVDA | 2017-07-31 | 2026-11-30 | 69 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| TDG | 2012-11-30 | 2025-10-31 | 68 | 2012, 2013, 2014, 2015, 2016, 2017, 2020, 2025 |
| LOTB.BR | 2015-12-31 | 2025-03-31 | 66 | 2015, 2016, 2017, 2021, 2022, 2023, 2024, 2025 |
| MPWR | 2015-06-30 | 2022-11-30 | 65 | 2015, 2016, 2017, 2018, 2019, 2021, 2022 |
| ANET | 2017-07-31 | 2026-12-31 | 64 | 2017, 2018, 2019, 2024, 2025, 2026 |
| NOW | 2015-07-31 | 2025-09-30 | 59 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| SHOP.TO | 2018-10-31 | 2026-06-30 | 59 | 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| VEEV | 2017-05-31 | 2022-02-28 | 58 | 2017, 2018, 2019, 2020, 2021, 2022 |
| AVGO | 2015-04-30 | 2026-12-31 | 56 | 2015, 2016, 2017, 2018, 2025, 2026 |
| ERF.PA | 2012-11-30 | 2022-05-31 | 53 | 2012, 2013, 2014, 2017, 2018, 2021, 2022 |
| TSLA | 2013-11-29 | 2023-01-31 | 53 | 2013, 2014, 2015, 2016, 2020, 2021, 2022, 2023 |
| FTNT | 2015-11-30 | 2023-10-31 | 52 | 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| PME.AX | 2021-04-30 | 2026-04-30 | 52 | 2021, 2022, 2023, 2024, 2025, 2026 |
| EVO.ST | 2018-07-31 | 2022-08-31 | 50 | 2018, 2019, 2020, 2021, 2022 |
| 0700.HK | 2015-04-30 | 2019-03-29 | 48 | 2015, 2016, 2017, 2018, 2019 |
| ADBE | 2017-10-31 | 2021-09-30 | 48 | 2017, 2018, 2019, 2020, 2021 |
| FIX | 2023-02-28 | 2026-12-31 | 47 | 2023, 2024, 2025, 2026 |
| DOL.TO | 2013-05-31 | 2024-05-31 | 46 | 2013, 2014, 2016, 2017, 2018, 2023, 2024 |
| PANW | 2015-11-30 | 2025-06-30 | 46 | 2015, 2016, 2019, 2020, 2022, 2023, 2024, 2025 |
| 003230.KS | 2018-07-31 | 2026-12-31 | 45 | 2018, 2019, 2023, 2024, 2025, 2026 |
| NTRA | 2021-01-29 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| TEAM | 2018-12-31 | 2022-05-31 | 42 | 2018, 2019, 2020, 2021, 2022 |
| FTAI | 2018-06-29 | 2026-10-30 | 41 | 2018, 2024, 2025, 2026 |
| REGN | 2012-12-31 | 2016-03-31 | 40 | 2012, 2013, 2014, 2015, 2016 |
| XYZ | 2018-10-31 | 2022-05-31 | 39 | 2018, 2019, 2020, 2021, 2022 |
| HTHT | 2014-07-31 | 2019-09-30 | 39 | 2014, 2016, 2017, 2018, 2019 |
| PGHN.SW | 2016-05-31 | 2022-04-29 | 39 | 2016, 2017, 2018, 2021, 2022 |
| 068270.KS | 2012-11-30 | 2019-04-30 | 38 | 2012, 2013, 2015, 2016, 2017, 2018, 2019 |
| 196170.KQ | 2019-11-29 | 2026-07-31 | 38 | 2019, 2020, 2021, 2024, 2025, 2026 |
| CCL-B.TO | 2014-10-31 | 2017-11-30 | 38 | 2014, 2015, 2016, 2017 |
| BKNG | 2012-11-30 | 2024-12-31 | 37 | 2012, 2013, 2014, 2015, 2024 |
| TWLO | 2019-04-30 | 2022-04-29 | 37 | 2019, 2020, 2021, 2022 |
| INCY | 2014-04-30 | 2017-03-31 | 36 | 2014, 2015, 2016, 2017 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 10, 2013: 20, 2014: 22, 2015: 22, 2016: 21, 2017: 21, 2018: 22, 2019: 19, 2020: 16, 2021: 13, 2022: 27, 2023: 24, 2024: 21, 2025: 19, 2026: 21. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| 2382.HK | 2014-04-30 | 2018-08-31 | 40 | 2014, 2015, 2016, 2017, 2018 |
| TSLA | 2013-11-29 | 2022-09-30 | 39 | 2013, 2014, 2015, 2020, 2021, 2022 |
| NVDA | 2017-07-31 | 2025-03-31 | 37 | 2017, 2018, 2021, 2022, 2024, 2025 |
| DXCM | 2014-02-28 | 2020-07-31 | 36 | 2014, 2015, 2016, 2019, 2020 |
| SHOP.TO | 2018-10-31 | 2021-11-30 | 33 | 2018, 2019, 2020, 2021 |
| NFLX | 2014-04-30 | 2019-04-30 | 30 | 2014, 2015, 2016, 2017, 2018, 2019 |
| 196170.KQ | 2019-12-31 | 2025-01-31 | 30 | 2019, 2020, 2021, 2024, 2025 |
| 6920.T | 2019-10-31 | 2022-02-28 | 29 | 2019, 2020, 2021, 2022 |
| HTHT | 2016-11-30 | 2019-03-29 | 28 | 2016, 2017, 2018, 2019 |
| 003230.KS | 2018-07-31 | 2026-02-27 | 25 | 2018, 2023, 2024, 2025, 2026 |
| CSU.TO | 2012-11-30 | 2016-02-29 | 25 | 2012, 2013, 2014, 2015, 2016 |
| FIX | 2023-02-28 | 2026-07-31 | 25 | 2023, 2024, 2026 |
| 068270.KS | 2016-01-29 | 2019-02-28 | 25 | 2016, 2018, 2019 |
| EVO.ST | 2018-07-31 | 2022-01-31 | 25 | 2018, 2020, 2021, 2022 |
| AXON | 2014-12-31 | 2024-08-30 | 24 | 2014, 2015, 2019, 2020, 2024 |
| ANET | 2017-08-31 | 2024-06-28 | 23 | 2017, 2018, 2024 |
| PLTR | 2024-10-31 | 2026-12-31 | 23 | 2024, 2025, 2026 |
| REA.AX | 2013-01-31 | 2014-08-29 | 20 | 2013, 2014 |
| VEEV | 2017-05-31 | 2020-04-30 | 18 | 2017, 2018, 2019, 2020 |
| AVGO | 2015-04-30 | 2016-09-30 | 18 | 2015, 2016 |
| PANW | 2015-11-30 | 2023-04-28 | 17 | 2015, 2016, 2022, 2023 |
| TEAM | 2018-12-31 | 2020-05-29 | 17 | 2018, 2019, 2020 |
| TWLO | 2019-04-30 | 2020-09-30 | 17 | 2019, 2020 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| REGN | 2012-12-31 | 2015-01-30 | 17 | 2012, 2013, 2014, 2015 |
| FTAI | 2024-01-31 | 2025-05-30 | 17 | 2024, 2025 |
| FTNT | 2019-11-29 | 2023-05-31 | 17 | 2019, 2022, 2023 |
| ERF.PA | 2012-11-30 | 2014-03-31 | 17 | 2012, 2013, 2014 |
| 003670.KS | 2022-04-29 | 2024-03-29 | 16 | 2022, 2023, 2024 |
| 298040.KS | 2025-10-31 | 2026-12-31 | 15 | 2025, 2026 |
| CRDO | 2025-06-30 | 2026-10-30 | 15 | 2025, 2026 |
| 090430.KS | 2015-04-30 | 2016-06-30 | 15 | 2015, 2016 |
| MELI | 2017-07-31 | 2020-11-30 | 15 | 2017, 2018, 2019, 2020 |
| TFII.TO | 2013-01-31 | 2023-03-31 | 15 | 2013, 2022, 2023 |
| AMZN | 2016-04-29 | 2018-08-31 | 15 | 2016, 2017, 2018 |
| INCY | 2014-08-29 | 2015-09-30 | 14 | 2014, 2015 |
| WTC.AX | 2022-05-31 | 2023-07-31 | 14 | 2022, 2023 |
| SE | 2020-12-31 | 2022-01-31 | 14 | 2020, 2021, 2022 |
| SMCI | 2015-02-27 | 2025-03-31 | 14 | 2015, 2024, 2025 |
| CLS.TO | 2025-08-29 | 2026-09-30 | 14 | 2025, 2026 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 10, 2013: 20, 2014: 22, 2015: 22, 2016: 21, 2017: 21, 2018: 22, 2019: 19, 2020: 16, 2021: 13, 2022: 27, 2023: 24, 2024: 21, 2025: 19, 2026: 21. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| 2382.HK | 2014-04-30 | 2018-08-31 | 40 | 2014, 2015, 2016, 2017, 2018 |
| TSLA | 2013-11-29 | 2022-09-30 | 39 | 2013, 2014, 2015, 2020, 2021, 2022 |
| NVDA | 2017-07-31 | 2025-03-31 | 37 | 2017, 2018, 2021, 2022, 2024, 2025 |
| DXCM | 2014-02-28 | 2020-07-31 | 36 | 2014, 2015, 2016, 2019, 2020 |
| SHOP.TO | 2018-10-31 | 2021-11-30 | 33 | 2018, 2019, 2020, 2021 |
| NFLX | 2014-04-30 | 2019-04-30 | 30 | 2014, 2015, 2016, 2017, 2018, 2019 |
| 196170.KQ | 2019-12-31 | 2025-01-31 | 30 | 2019, 2020, 2021, 2024, 2025 |
| 6920.T | 2019-10-31 | 2022-02-28 | 29 | 2019, 2020, 2021, 2022 |
| HTHT | 2016-11-30 | 2019-03-29 | 28 | 2016, 2017, 2018, 2019 |
| 003230.KS | 2018-07-31 | 2026-02-27 | 25 | 2018, 2023, 2024, 2025, 2026 |
| CSU.TO | 2012-11-30 | 2016-02-29 | 25 | 2012, 2013, 2014, 2015, 2016 |
| FIX | 2023-02-28 | 2026-07-31 | 25 | 2023, 2024, 2026 |
| 068270.KS | 2016-01-29 | 2019-02-28 | 25 | 2016, 2018, 2019 |
| EVO.ST | 2018-07-31 | 2022-01-31 | 25 | 2018, 2020, 2021, 2022 |
| AXON | 2014-12-31 | 2024-08-30 | 24 | 2014, 2015, 2019, 2020, 2024 |
| ANET | 2017-08-31 | 2024-06-28 | 23 | 2017, 2018, 2024 |
| PLTR | 2024-10-31 | 2026-12-31 | 23 | 2024, 2025, 2026 |
| REA.AX | 2013-01-31 | 2014-08-29 | 20 | 2013, 2014 |
| VEEV | 2017-05-31 | 2020-04-30 | 18 | 2017, 2018, 2019, 2020 |
| AVGO | 2015-04-30 | 2016-09-30 | 18 | 2015, 2016 |
| PANW | 2015-11-30 | 2023-04-28 | 17 | 2015, 2016, 2022, 2023 |
| TEAM | 2018-12-31 | 2020-05-29 | 17 | 2018, 2019, 2020 |
| TWLO | 2019-04-30 | 2020-09-30 | 17 | 2019, 2020 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| REGN | 2012-12-31 | 2015-01-30 | 17 | 2012, 2013, 2014, 2015 |
| FTAI | 2024-01-31 | 2025-05-30 | 17 | 2024, 2025 |
| FTNT | 2019-11-29 | 2023-05-31 | 17 | 2019, 2022, 2023 |
| ERF.PA | 2012-11-30 | 2014-03-31 | 17 | 2012, 2013, 2014 |
| 003670.KS | 2022-04-29 | 2024-03-29 | 16 | 2022, 2023, 2024 |
| 298040.KS | 2025-10-31 | 2026-12-31 | 15 | 2025, 2026 |
| CRDO | 2025-06-30 | 2026-10-30 | 15 | 2025, 2026 |
| 090430.KS | 2015-04-30 | 2016-06-30 | 15 | 2015, 2016 |
| MELI | 2017-07-31 | 2020-11-30 | 15 | 2017, 2018, 2019, 2020 |
| TFII.TO | 2013-01-31 | 2023-03-31 | 15 | 2013, 2022, 2023 |
| AMZN | 2016-04-29 | 2018-08-31 | 15 | 2016, 2017, 2018 |
| INCY | 2014-08-29 | 2015-09-30 | 14 | 2014, 2015 |
| WTC.AX | 2022-05-31 | 2023-07-31 | 14 | 2022, 2023 |
| SE | 2020-12-31 | 2022-01-31 | 14 | 2020, 2021, 2022 |
| SMCI | 2015-02-27 | 2025-03-31 | 14 | 2015, 2024, 2025 |
| CLS.TO | 2025-08-29 | 2026-09-30 | 14 | 2025, 2026 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 10, 2013: 19, 2014: 22, 2015: 21, 2016: 19, 2017: 20, 2018: 21, 2019: 19, 2020: 18, 2021: 16, 2022: 28, 2023: 27, 2024: 24, 2025: 19, 2026: 21. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| 6920.T | 2017-06-30 | 2023-01-31 | 52 | 2017, 2018, 2019, 2020, 2021, 2022, 2023 |
| NVDA | 2017-04-28 | 2025-01-31 | 44 | 2017, 2018, 2021, 2022, 2023, 2024, 2025 |
| SHOP.TO | 2017-12-29 | 2021-11-30 | 43 | 2017, 2018, 2019, 2020, 2021 |
| TSLA | 2013-11-29 | 2022-09-30 | 39 | 2013, 2014, 2015, 2020, 2021, 2022 |
| 2382.HK | 2014-04-30 | 2018-07-31 | 36 | 2014, 2015, 2016, 2017, 2018 |
| GMAB.CO | 2014-01-31 | 2017-06-30 | 33 | 2014, 2015, 2016, 2017 |
| ANET | 2017-09-29 | 2024-01-31 | 29 | 2017, 2018, 2022, 2023, 2024 |
| 196170.KQ | 2019-12-31 | 2025-01-31 | 29 | 2019, 2020, 2021, 2024, 2025 |
| DXCM | 2014-02-28 | 2020-07-31 | 28 | 2014, 2015, 2016, 2019, 2020 |
| HTHT | 2016-11-30 | 2019-03-29 | 24 | 2016, 2017, 2018, 2019 |
| EVO.ST | 2018-10-31 | 2021-12-31 | 23 | 2018, 2020, 2021 |
| AVGO | 2014-11-28 | 2016-09-30 | 21 | 2014, 2015, 2016 |
| PLTR | 2024-10-31 | 2026-12-31 | 21 | 2024, 2025, 2026 |
| AXON | 2013-08-30 | 2024-04-30 | 21 | 2013, 2014, 2015, 2019, 2020, 2024 |
| TEAM | 2018-08-31 | 2020-04-30 | 20 | 2018, 2019, 2020 |
| NFLX | 2014-04-30 | 2019-02-28 | 20 | 2014, 2015, 2016, 2017, 2018, 2019 |
| NEM.DE | 2015-09-30 | 2019-01-31 | 20 | 2015, 2016, 2017, 2019 |
| WTC.AX | 2018-11-30 | 2023-07-31 | 19 | 2018, 2019, 2022, 2023 |
| PANW | 2015-06-30 | 2023-07-31 | 19 | 2015, 2016, 2022, 2023 |
| 003230.KS | 2018-07-31 | 2025-09-30 | 18 | 2018, 2023, 2024, 2025 |
| APP | 2024-11-29 | 2026-05-29 | 18 | 2024, 2025, 2026 |
| PNDORA.CO | 2014-03-31 | 2016-02-29 | 18 | 2014, 2015, 2016 |
| FIX | 2023-02-28 | 2026-06-30 | 18 | 2023, 2024, 2026 |
| 068270.KS | 2016-01-29 | 2018-12-31 | 17 | 2016, 2018 |
| TWLO | 2019-04-30 | 2020-09-30 | 17 | 2019, 2020 |
| ERF.PA | 2012-11-30 | 2014-02-28 | 16 | 2012, 2013, 2014 |
| GILD | 2013-02-28 | 2014-09-30 | 16 | 2013, 2014 |
| RKLB | 2025-05-30 | 2026-09-30 | 16 | 2025, 2026 |
| CRDO | 2025-02-28 | 2026-10-30 | 16 | 2025, 2026 |
| FTAI | 2023-12-29 | 2025-04-30 | 16 | 2023, 2024, 2025 |
| REGN | 2012-11-30 | 2014-01-31 | 15 | 2012, 2013, 2014 |
| 090430.KS | 2015-04-30 | 2016-06-30 | 15 | 2015, 2016 |
| 298040.KS | 2025-10-31 | 2026-12-31 | 15 | 2025, 2026 |
| REA.AX | 2013-02-28 | 2014-05-30 | 15 | 2013, 2014 |
| 8136.T | 2023-03-31 | 2024-04-30 | 14 | 2023, 2024 |
| ASM.AS | 2020-09-30 | 2022-07-29 | 14 | 2020, 2021, 2022 |
| ALL.AX | 2016-07-29 | 2017-10-31 | 14 | 2016, 2017 |
| CLS.TO | 2025-08-29 | 2026-09-30 | 14 | 2025, 2026 |
| SE | 2020-12-31 | 2022-01-31 | 14 | 2020, 2021, 2022 |
| OKTA | 2019-11-29 | 2020-11-30 | 13 | 2019, 2020 |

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
| MSFT | 2016 | 2011-12-30 | 2013-10-31 | +1818% |

## 6. Data coverage

- FMP symbols requested: 1350; with income statements: 1349; with ≥ 40 quarters (10y): 1216; median first quarter: 2004-03-31; median earnings rows: 72
- Tickers with usable quarters: 1349; median quarters per ticker: 73; earliest usable quarter overall: 1985-01-31

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
