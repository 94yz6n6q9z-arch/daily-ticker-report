# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-02 04:28 UTC · 181 month-ends 2011-12-30 → 2026-12-31 · 693 tickers with prices · 779 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6835 | +0.7% | +2.0% | +4.6% | +9.9% | 49% | +23.0% | +1.8% |
| 2 | 7368 | +0.2% | +0.9% | +1.7% | +4.2% | 50% | +17.6% | -4.1% |
| 3 | 7640 | +0.3% | +0.8% | +1.7% | +4.2% | 51% | +17.6% | -4.2% |
| 4 | 7883 | +0.2% | +0.8% | +1.8% | +4.6% | 52% | +17.9% | -3.7% |
| 5 | 7907 | +0.8% | +2.0% | +3.3% | +6.8% | 55% | +20.1% | -1.5% |
| 6 | 7887 | +0.6% | +1.8% | +3.8% | +8.3% | 55% | +21.6% | -0.1% |
| 7 | 7866 | +0.6% | +2.0% | +4.5% | +10.2% | 58% | +23.5% | +1.8% |
| 8 | 7823 | +0.8% | +2.4% | +4.7% | +9.5% | 55% | +22.7% | +1.2% |
| 9 | 7695 | +0.8% | +2.4% | +5.3% | +11.2% | 57% | +24.6% | +2.9% |
| 10 | 7358 | +1.0% | +3.3% | +7.2% | +14.3% | 57% | +27.7% | +6.0% |

Top decile minus bottom decile, 12M excess return: **+4.4 pp**; rank correlation of decile vs 12M excess: **0.71**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 70515 | 15.4% | 4.2% | 4.9% |
| Score decile 10 | 6838 | 23.4% | 6.7% | 7.1% |
| Score decile 1 | 6290 | 19.3% | 7.0% | 8.1% |
| Score top quintile ∩ buy state | 5702 | 21.4% | 6.3% | 6.1% |
| Score top decile ∩ buy state | 2966 | 22.9% | 7.2% | 7.4% |
| Financials lane top decile ∩ buy state | 411 | 14.6% | 1.5% | 6.3% |
| Current gates proxy | 8823 | 18.8% | 6.1% | 8.5% |
| Inflection (buy state + accelerating growth) | 10018 | 17.8% | 5.3% | 5.3% |
| Score top quintile ∩ buy state OR Inflection | 12432 | 18.0% | 5.1% | 5.2% |
| Buy state, any score (all tickers) | 28798 | 14.7% | 4.1% | 4.5% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +15.7% / 61% (n=3653)
- 2020–22: +2.5% / 46% (n=1508)
- 2023–26: +21.8% / 57% (n=1677)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 34854 | +0.7% / +0.2% | 51% | +1.8% / +0.6% | 52% | +8.3% / +1.6% | 52% | +0.1% | +0.8% |
| Caution | 18743 | +0.4% / +0.1% | 51% | +1.1% / +0.2% | 51% | +5.1% / +0.2% | 50% | -0.0% | -1.6% |
| Ignition | 8 | +7.0% / +6.3% | 62% | +16.9% / -4.9% | 38% | +35.8% / +4.6% | 57% | +5.6% | +29.2% |
| Pullback-buy | 198 | +1.1% / -0.0% | 50% | +1.7% / +0.0% | 50% | +12.4% / +1.5% | 52% | +0.8% | +5.6% |
| Breakout | 3685 | +0.5% / +0.0% | 50% | +1.7% / +0.4% | 51% | +8.7% / +1.9% | 53% | +0.0% | +2.6% |
| Confirmed trend | 27192 | +0.6% / +0.1% | 51% | +1.7% / +0.4% | 51% | +8.0% / +2.2% | 53% | +0.2% | +2.1% |
| Base | 28617 | +0.2% / +0.0% | 50% | +0.9% / +0.3% | 51% | +3.6% / +0.5% | 51% | -0.2% | -2.3% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 3839 | +0.9% | +3.0% | +14.1% | 58% |
| Caution | 2358 | +0.8% | +2.8% | +11.7% | 56% |
| Pullback-buy | 34 | +4.0% | +1.7% | +10.0% | 70% |
| Breakout | 737 | +1.0% | +1.8% | +11.2% | 54% |
| Confirmed trend | 5233 | +1.0% | +3.4% | +13.9% | 58% |
| Base | 2896 | +0.7% | +2.1% | +9.9% | 56% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2011-12-30 → 2026-11-30 (180 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +11.2% | +22.8% | 0.57 | -40.2% | 48% | 3 |
| Financials lane: top quintile ∩ Buy state | +16.2% | +19.5% | 0.87 | -42.2% | 60% | 5 |
| Score top decile | +25.6% | +19.6% | 1.27 | -33.7% | 67% | 41 |
| Score top quintile ∩ Buy state | +27.3% | +20.8% | 1.27 | -29.9% | 67% | 33 |
| Score top decile ∩ Buy state | +27.8% | +21.5% | 1.26 | -30.0% | 64% | 17 |
| Score top decile ∩ Confirmed trend | +29.1% | +22.3% | 1.27 | -29.0% | 65% | 15 |
| Buy state only (all tickers) | +20.2% | +15.4% | 1.28 | -19.1% | 67% | 172 |
| Inflection (buy state + accelerating growth) | +24.3% | +18.0% | 1.31 | -25.2% | 66% | 60 |
| Score top quintile ∩ Buy state OR Inflection | +24.2% | +17.7% | 1.32 | -24.5% | 65% | 73 |
| Current gates proxy (beat≥2Q, rev≥20%) | +27.9% | +19.2% | 1.39 | -22.9% | 67% | 55 |
| 12-1 momentum top decile (all) | +30.3% | +22.7% | 1.29 | -30.4% | 72% | 63 |
| Scored universe (equal weight) | +20.5% | +15.7% | 1.27 | -25.6% | 67% | 421 |
| All tickers (equal weight) | +18.6% | +15.2% | 1.21 | -24.5% | 69% | 626 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +26.7% | +21.2% | 1.23 | -31.8% | 61% | 17 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +27.5% | +21.9% | 1.23 | -30.8% | 61% | 15 |
| Score top decile + NDX storm-warning regime | +25.0% | +18.4% | 1.31 | -23.4% | 63% | 41 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +24.0% | +17.3% | 1.34 | -20.3% | 62% | 60 |
| Scored universe (equal weight) + NDX storm-warning regime | +20.0% | +14.2% | 1.37 | -17.6% | 64% | 421 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +27.3% | +21.3% | 1.25 | -30.0% | 61% | 17 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +28.0% | +22.0% | 1.24 | -29.0% | 61% | 15 |
| Score top decile + NDX storm-warning, all-or-nothing | +25.5% | +18.4% | 1.34 | -19.3% | 63% | 41 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +24.1% | +17.4% | 1.34 | -19.3% | 63% | 60 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +20.1% | +14.4% | 1.35 | -22.1% | 64% | 421 |
| S&P 500 | +12.4% | +13.9% | 0.91 | -24.8% | 66% |  |
| S&P 500 + NDX storm-warning regime | +12.3% | +12.5% | 0.99 | -19.1% | 63% |  |
| MSCI ACWI (ETF) | +10.9% | +13.6% | 0.83 | -25.7% | 66% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **1034** across 514 tickers (835 episodes in names with fundamentals). Median gain 182%, median length 604 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 1034 | 93% | **80%** | 49% | 49% |
| Technical buy state (any) | with fundamentals | 835 | 95% | **81%** | 51% | 50% |
| Score top quintile | with fundamentals | 835 | 52% | **43%** | 34% |  |
| Score top quintile ∩ buy state | with fundamentals | 835 | 46% | **34%** | 20% | 37% |
| Current gates proxy | with fundamentals | 835 | 46% | **31%** | 22% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 835 | 80% | **61%** | 34% | 41% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 835 | 83% | **65%** | 38% | 44% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=1003): median drawdown from peak when the state first turned Caution/Exit **-19%**; median worst drawdown in the 12 months after the peak -40%; episodes with no Caution/Exit within the sample: 3%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2011 | 1 | 0% | 100% | 100% | 100% |
| 2012 | 51 | 41% | 71% | 75% | 92% |
| 2013 | 23 | 65% | 61% | 74% | 96% |
| 2014 | 13 | 38% | 54% | 69% | 100% |
| 2015 | 13 | 62% | 100% | 100% | 100% |
| 2016 | 65 | 40% | 74% | 77% | 91% |
| 2017 | 27 | 48% | 70% | 74% | 81% |
| 2018 | 22 | 73% | 100% | 100% | 100% |
| 2019 | 46 | 57% | 70% | 78% | 91% |
| 2020 | 255 | 16% | 54% | 56% | 75% |
| 2021 | 6 | 0% | 17% | 17% | 17% |
| 2022 | 90 | 52% | 64% | 70% | 76% |
| 2023 | 62 | 42% | 71% | 74% | 89% |
| 2024 | 59 | 41% | 68% | 76% | 86% |
| 2025 | 90 | 13% | 44% | 47% | 80% |
| 2026 | 12 | 0% | 0% | 0% | 0% |

**The 25 largest episodes (names with fundamentals):**

| Ticker | Start | Peak | Gain | Score+state flag | Captured | Inflection flag | Captured | Union caught | Exit drawdown |
|---|---|---|---:|---|---:|---|---:|---|---:|
| 267260.KS | 2019-09-27 | 2026-05-07 | +12843% | 2024-01-31 | 9% | 2022-07-29 | 37% | yes | -28% |
| 298040.KS | 2022-07-13 | 2026-05-07 | +8326% | 2025-02-28 | 12% | 2023-05-31 | 64% | yes | -47% |
| SHOP.TO | 2016-01-13 | 2021-11-19 | +7789% | 2017-01-31 | 42% | 2016-07-29 | 63% | yes | -20% |
| SMCI | 2020-03-18 | 2024-03-13 | +7335% | 2022-08-31 | 24% | 2021-02-26 | 48% | yes | -34% |
| FIX | 2020-03-16 | 2026-06-22 | +6683% | 2021-01-29 | 56% | 2021-01-29 | 56% | yes | -25% |
| SNDK | 2025-02-13 | 2026-06-25 | +6386% | 2026-05-29 | 1% | 2026-01-30 | 5% | yes | -48% |
| 285A.T | 2024-12-18 | 2026-06-22 | +6359% | 2026-05-29 | 1% | 2026-02-27 | 6% | yes | -57% |
| VIPS | 2012-03-23 | 2015-04-10 | +5355% | 2013-03-29 | 17% | 2013-03-29 | 17% | yes | -26% |
| 402340.KS | 2023-03-15 | 2026-06-22 | +4614% | 2024-05-31 | 47% | 2024-05-31 | 47% | yes | -43% |
| CLS.TO | 2022-08-26 | 2026-06-02 | +4284% | 2025-07-31 | 3% | 2024-04-30 | 23% | yes | -30% |
| VRT | 2022-06-13 | 2026-05-14 | +3915% | 2023-10-31 | 22% | 2023-04-28 | 62% | yes | -36% |
| APP | 2022-09-21 | 2025-12-22 | +3370% | 2024-02-29 | 33% | 2023-07-31 | 66% | yes | -36% |
| CVNA | 2017-04-28 | 2021-08-10 | +3234% | – |  | 2018-04-30 | 41% | yes | -18% |
| SE | 2018-03-14 | 2021-10-19 | +3191% | 2019-08-30 | 33% | 2019-02-28 | 50% | yes | -22% |
| 000660.KS | 2023-03-15 | 2026-06-22 | +3132% | 2025-06-30 | 25% | 2023-10-31 | 69% | yes | -37% |
| CRDO | 2022-05-10 | 2026-06-22 | +3111% | 2025-06-30 | 7% | 2023-01-31 | 53% | yes | -32% |
| 196170.KQ | 2017-03-08 | 2020-09-02 | +3022% | 2017-10-31 | 78% | 2017-10-31 | 78% | yes | -36% |
| RKLB | 2023-10-11 | 2026-05-27 | +3010% | 2025-12-31 | 4% | 2024-09-30 | 48% | yes | -32% |
| 000150.KS | 2022-09-28 | 2026-06-01 | +2799% | – |  | 2025-07-31 | 9% | yes | -34% |
| 010120.KS | 2022-08-05 | 2026-05-07 | +2716% | 2023-07-31 | 48% | 2023-04-28 | 88% | yes | -41% |
| 2382.HK | 2013-11-08 | 2018-06-12 | +2650% | 2014-06-30 | 57% | 2014-06-30 | 57% | yes | -25% |
| LITE | 2023-11-27 | 2026-10-06 | +2535% | 2026-09-30 | 1% | 2024-07-31 | 82% | yes | -26% |
| BE | 2023-12-11 | 2026-06-22 | +2460% | 2025-10-31 | 7% | 2025-10-31 | 7% | yes | -40% |
| ARGX.BR | 2016-12-22 | 2021-02-11 | +2362% | – |  | 2020-07-31 | 3% | no | -27% |
| FTAI | 2022-06-13 | 2026-02-26 | +2252% | 2023-07-31 | 40% | 2023-01-31 | 61% | yes | -19% |
| CRS | 2022-07-01 | 2026-07-06 | +2249% | 2023-10-31 | 40% | 2023-01-31 | 54% | yes | -37% |
| ATI | 2020-03-12 | 2026-08-17 | +2218% | – |  | 2020-12-31 | 58% | yes | -29% |
| 012450.KS | 2022-04-20 | 2026-04-13 | +2186% | 2023-04-28 | 53% | 2022-12-30 | 72% | yes | -24% |
| HWM | 2020-03-16 | 2026-08-18 | +2121% | 2024-02-29 | 16% | 2021-02-26 | 45% | yes | -16% |
| PLTR | 2022-08-11 | 2025-11-03 | +2099% | 2023-05-31 | 62% | 2023-05-31 | 62% | yes | -29% |

## 7. Daily cadence — buy the day the confirmation prints (vs acting at month-ends)

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.


**Universe: core list + fintech add-on** (financials-lane names in the pooled growth top 5% with quality above the bottom quarter join the list; exclusions kept).

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +27.8% | -41.7% | 2026-11-23 | 1.18 | 1188 | 37% | +8.1% | -2.7% | 7% | 0% | 53 / 92 | 19.9 | 34 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +26.8% | -40.4% | 2026-11-23 | 1.17 | 1188 | 37% | +8.1% | -2.7% | 7% | 0% | 53 / 92 | 19.9 | 34 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +27.8% | -37.7% | 2026-11-23 | 1.20 | 1038 | 39% | +8.7% | -2.4% | 7% | 0% | 70 / 100 | 19.0 | 34 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +30.5% | -32.6% | 2026-11-20 | 1.25 | 701 | 44% | +13.0% | -2.2% | 11% | 1% | 99 / 138 | 17.7 | 34 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +29.4% | -29.8% | 2026-11-20 | 1.26 | 701 | 44% | +13.0% | -2.2% | 11% | 1% | 99 / 138 | 17.7 | 34 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.6% | -30.1% | 2026-11-23 | 1.16 | 625 | 43% | +10.1% | -2.6% | 10% | 0% | 99 / 138 | 15.7 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +32.9% | -34.2% | 2026-11-20 | 1.30 | 567 | 48% | +17.8% | -1.2% | 13% | 2% | 126 / 170 | 17.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +31.6% | -30.4% | 2026-11-20 | 1.32 | 567 | 48% | +17.8% | -1.2% | 13% | 2% | 126 / 170 | 17.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +31.7% | -29.5% | 2026-11-20 | 1.33 | 567 | 48% | +17.6% | -1.2% | 13% | 2% | 126 / 170 | 17.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +28.0% | -35.0% | 2026-11-23 | 1.19 | 538 | 46% | +12.2% | -2.1% | 11% | 1% | 118 / 157 | 15.5 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +30.6% | -27.7% | 2025-04-07 | 1.36 | 682 | 47% | +17.0% | -1.4% | 13% | 2% | 128 / 173 | 21.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +30.2% | -27.7% | 2025-04-07 | 1.36 | 698 | 47% | +16.9% | -1.4% | 13% | 2% | 127 / 173 | 22.0 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +26.8% | -30.2% | 2026-11-20 | 1.25 | 559 | 50% | +30.5% | -0.1% | 18% | 5% | 189 / 328 | 33.5 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +27.7% | -31.2% | 2026-11-20 | 1.25 | 524 | 48% | +26.2% | -1.5% | 17% | 5% | 168 / 286 | 27.4 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +31.0% | -33.6% | 2026-11-20 | 1.30 | 570 | 49% | +19.3% | -0.2% | 14% | 2% | 146 / 199 | 20.7 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +30.8% | -32.7% | 2026-11-20 | 1.30 | 578 | 49% | +19.2% | -0.3% | 14% | 3% | 141 / 191 | 20.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +31.1% | -32.9% | 2026-11-20 | 1.31 | 590 | 49% | +20.8% | -0.5% | 14% | 3% | 136 / 193 | 20.8 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +28.0% | -27.9% | 2026-11-20 | 1.29 | 567 | 48% | +17.8% | -1.2% | 13% | 2% | 126 / 170 | 17.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +24.2% | -30.5% | 2019-03-06 | 1.18 | 567 | 48% | +17.8% | -1.2% | 13% | 2% | 126 / 170 | 17.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +28.7% | -29.3% | 2022-05-09 | 1.28 | 567 | 48% | +17.8% | -1.2% | 13% | 2% | 126 / 170 | 17.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +33.2% | -34.1% | 2020-03-20 | 1.28 | 567 | 48% | +17.8% | -1.2% | 13% | 2% | 126 / 170 | 17.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +24.0% | -31.5% | 2026-11-20 | 1.14 | 589 | 50% | +9.7% | -0.2% | 9% | 1% | 92 / 137 | 14.7 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +28.5% | -26.6% | 2026-11-20 | 1.26 | 582 | 47% | +12.9% | -1.2% | 13% | 2% | 112 / 157 | 16.7 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +29.8% | -30.8% | 2026-11-20 | 1.25 | 482 | 44% | +16.3% | -2.6% | 12% | 1% | 108 / 158 | 13.9 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +30.4% | -26.3% | 2026-11-20 | 1.31 | 544 | 48% | +16.8% | -1.0% | 12% | 1% | 124 / 169 | 16.8 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +32.7% | -28.2% | 2026-11-20 | 1.37 | 513 | 47% | +18.6% | -1.4% | 13% | 1% | 125 / 169 | 15.9 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +29.9% | -27.2% | 2018-12-24 | 1.29 | 462 | 46% | +17.0% | -1.6% | 13% | 1% | 119 / 168 | 14.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +31.2% | -28.2% | 2026-11-25 | 1.31 | 442 | 48% | +18.9% | -1.3% | 13% | 1% | 124 / 166 | 13.4 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +36.1% | -28.8% | 2026-11-20 | 1.51 | 755 | 50% | +23.3% | -0.1% | 16% | 1% | 127 / 170 | 23.5 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +36.5% | -29.8% | 2025-04-07 | 1.52 | 755 | 50% | +22.7% | -0.3% | 15% | 1% | 127 / 170 | 23.5 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +25.3% | -26.7% | 2026-11-05 | 1.21 | 567 | 48% | +17.8% | -1.2% | 13% | 2% | 126 / 170 | 17.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +27.5% | -28.3% | 2026-11-20 | 1.26 | 567 | 48% | +17.8% | -1.2% | 13% | 2% | 126 / 170 | 17.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +25.5% | -26.7% | 2026-11-05 | 1.21 | 567 | 48% | +17.8% | -1.2% | 13% | 2% | 126 / 170 | 17.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +26.5% | -23.2% | 2019-01-14 | 1.25 | 567 | 48% | +17.8% | -1.2% | 13% | 2% | 126 / 170 | 17.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +40.0% | -30.4% | 2026-11-20 | 1.41 | 567 | 48% | +17.8% | -1.2% | 13% | 2% | 126 / 170 | 17.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +32.6% | -30.4% | 2026-11-20 | 1.30 | 567 | 48% | +17.8% | -1.2% | 13% | 2% | 126 / 170 | 17.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +32.0% | -30.4% | 2026-11-20 | 1.30 | 567 | 48% | +17.8% | -1.2% | 13% | 2% | 126 / 170 | 17.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +30.3% | -30.4% | 2026-11-20 | 1.30 | 658 | 47% | +17.1% | -1.4% | 13% | 2% | 114 / 159 | 18.7 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +31.5% | -30.4% | 2026-11-20 | 1.32 | 658 | 47% | +17.1% | -1.4% | 13% | 2% | 114 / 159 | 18.7 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +35.0% | -30.6% | 2020-04-01 | 1.38 | 658 | 47% | +17.1% | -1.4% | 13% | 2% | 114 / 159 | 18.7 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +32.7% | -30.4% | 2026-11-20 | 1.34 | 658 | 47% | +17.1% | -1.4% | 13% | 2% | 114 / 159 | 18.7 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +36.2% | -31.6% | 2020-04-01 | 1.40 | 658 | 47% | +17.1% | -1.4% | 13% | 2% | 114 / 159 | 18.7 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +35.9% | -31.6% | 2020-04-01 | 1.39 | 658 | 47% | +17.1% | -1.4% | 13% | 2% | 114 / 159 | 18.7 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +31.4% | -30.4% | 2026-11-20 | 1.31 | 662 | 48% | +17.0% | -1.1% | 12% | 2% | 102 / 152 | 18.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +35.4% | -32.3% | 2020-04-01 | 1.39 | 662 | 48% | +17.0% | -1.1% | 12% | 2% | 102 / 152 | 18.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +35.8% | -33.3% | 2020-04-01 | 1.39 | 662 | 48% | +17.0% | -1.1% | 12% | 2% | 102 / 152 | 18.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +36.3% | -33.4% | 2020-04-01 | 1.40 | 662 | 48% | +17.0% | -1.1% | 12% | 2% | 102 / 152 | 18.2 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +31.4% | -30.4% | 2026-11-20 | 1.29 | 584 | 46% | +17.4% | -1.6% | 13% | 2% | 127 / 170 | 17.9 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +39.2% | -30.4% | 2026-11-20 | 1.44 | 584 | 46% | +17.4% | -1.6% | 13% | 2% | 127 / 170 | 17.9 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +39.4% | -30.4% | 2026-11-20 | 1.47 | 567 | 48% | +17.8% | -1.2% | 13% | 2% | 126 / 170 | 17.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +32.2% | -30.4% | 2026-11-20 | 1.26 | 567 | 48% | +17.8% | -1.2% | 13% | 2% | 126 / 170 | 17.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +34.0% | -30.9% | 2023-10-27 | 1.31 | 567 | 48% | +17.8% | -1.2% | 13% | 2% | 126 / 170 | 17.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +31.6% | -30.4% | 2026-11-20 | 1.31 | 567 | 48% | +17.8% | -1.2% | 13% | 2% | 126 / 170 | 17.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +32.2% | -30.4% | 2026-11-20 | 1.26 | 567 | 48% | +17.8% | -1.2% | 13% | 2% | 126 / 170 | 17.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +33.8% | -30.4% | 2026-11-20 | 1.30 | 567 | 48% | +17.8% | -1.2% | 13% | 2% | 126 / 170 | 17.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +32.8% | -30.4% | 2026-11-20 | 1.30 | 567 | 48% | +17.8% | -1.2% | 13% | 2% | 126 / 170 | 17.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +40.6% | -30.4% | 2026-11-20 | 1.44 | 567 | 48% | +17.8% | -1.2% | 13% | 2% | 126 / 170 | 17.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +42.5% | -30.9% | 2023-10-27 | 1.49 | 567 | 48% | +17.8% | -1.2% | 13% | 2% | 126 / 170 | 17.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +39.6% | -30.4% | 2026-11-20 | 1.48 | 567 | 48% | +17.8% | -1.2% | 13% | 2% | 126 / 170 | 17.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +40.6% | -30.4% | 2026-11-20 | 1.44 | 567 | 48% | +17.8% | -1.2% | 13% | 2% | 126 / 170 | 17.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +42.3% | -30.4% | 2026-11-20 | 1.48 | 567 | 48% | +17.8% | -1.2% | 13% | 2% | 126 / 170 | 17.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +34.4% | -30.4% | 2026-11-20 | 1.35 | 567 | 48% | +17.8% | -1.2% | 13% | 2% | 126 / 170 | 17.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +38.3% | -30.4% | 2026-11-20 | 1.42 | 567 | 48% | +17.8% | -1.2% | 13% | 2% | 126 / 170 | 17.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +40.2% | -30.4% | 2026-11-20 | 1.45 | 567 | 48% | +17.8% | -1.2% | 13% | 2% | 126 / 170 | 17.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +41.4% | -30.4% | 2026-11-20 | 1.47 | 567 | 48% | +17.8% | -1.2% | 13% | 2% | 126 / 170 | 17.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm, 2x in V windows | +43.8% | -28.8% | 2026-11-20 | 1.64 | 755 | 50% | +23.3% | -0.1% | 16% | 1% | 127 / 170 | 23.5 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +46.8% | -29.3% | 2023-10-26 | 1.65 | 755 | 50% | +23.3% | -0.1% | 16% | 1% | 127 / 170 | 23.5 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed [executed one close later] | +46.5% | -30.0% | 2023-10-27 | 1.64 | 755 | 50% | +22.7% | -0.3% | 15% | 1% | 127 / 170 | 23.5 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm, 2x in V windows | +43.3% | -29.6% | 2025-04-07 | 1.62 | 765 | 50% | +22.8% | -0.2% | 15% | 1% | 125 / 168 | 23.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +46.2% | -29.6% | 2025-04-07 | 1.63 | 765 | 50% | +22.8% | -0.2% | 15% | 1% | 125 / 168 | 23.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm, 2x in V windows | +43.5% | -31.5% | 2026-11-20 | 1.61 | 734 | 50% | +23.3% | -0.2% | 16% | 1% | 134 / 179 | 24.0 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +46.4% | -31.5% | 2026-11-20 | 1.62 | 734 | 50% | +23.3% | -0.2% | 16% | 1% | 134 / 179 | 24.0 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm, 2x in V windows | +41.6% | -32.7% | 2026-11-20 | 1.56 | 761 | 49% | +22.7% | -0.8% | 16% | 2% | 132 / 177 | 24.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +44.4% | -32.7% | 2026-11-20 | 1.57 | 761 | 49% | +22.7% | -0.8% | 16% | 2% | 132 / 177 | 24.6 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +40.1% | -29.2% | 2023-10-26 | 1.56 | 755 | 50% | +23.3% | -0.1% | 16% | 1% | 127 / 170 | 23.5 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book [executed one close later] | +40.2% | -29.9% | 2023-10-27 | 1.56 | 755 | 50% | +22.7% | -0.3% | 15% | 1% | 127 / 170 | 23.5 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +43.8% | -29.3% | 2023-10-26 | 1.62 | 755 | 50% | +23.3% | -0.1% | 16% | 1% | 127 / 170 | 23.5 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book [executed one close later] | +43.7% | -30.0% | 2023-10-27 | 1.61 | 755 | 50% | +22.7% | -0.3% | 15% | 1% | 127 / 170 | 23.5 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +45.1% | -29.3% | 2023-10-26 | 1.63 | 755 | 50% | +23.3% | -0.1% | 16% | 1% | 127 / 170 | 23.5 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book [executed one close later] | +45.2% | -30.0% | 2023-10-27 | 1.63 | 755 | 50% | +22.7% | -0.3% | 15% | 1% | 127 / 170 | 23.5 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +46.1% | -29.3% | 2023-10-26 | 1.65 | 755 | 50% | +23.3% | -0.1% | 16% | 1% | 127 / 170 | 23.5 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +46.2% | -30.0% | 2023-10-27 | 1.64 | 755 | 50% | +22.7% | -0.3% | 15% | 1% | 127 / 170 | 23.5 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +31.6% | -34.5% | 2026-11-20 | 1.28 | 666 | 48% | +17.5% | -0.8% | 12% | 2% | 128 / 171 | 20.9 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +30.2% | -30.5% | 2026-11-20 | 1.30 | 666 | 48% | +17.5% | -0.8% | 12% | 2% | 128 / 171 | 20.9 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +28.3% | -33.1% | 2026-11-23 | 1.22 | 675 | 47% | +13.7% | -1.4% | 11% | 1% | 119 / 157 | 19.4 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +31.2% | -34.7% | 2020-03-23 | 1.24 | 666 | 48% | +17.5% | -0.8% | 12% | 2% | 128 / 171 | 20.9 | 34 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +39.9% | -30.5% | 2026-11-20 | 1.45 | 666 | 48% | +17.5% | -0.8% | 12% | 2% | 128 / 171 | 20.9 | 34 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +29.3% | -39.3% | 2026-11-23 | 1.17 | 538 | 45% | +13.5% | -2.1% | 11% | 1% | 118 / 157 | 15.5 | 34 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +27.9% | -36.7% | 2026-11-23 | 1.15 | 538 | 45% | +13.5% | -2.1% | 11% | 1% | 118 / 157 | 15.5 | 34 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +29.2% | -34.6% | 2026-11-23 | 1.18 | 508 | 48% | +13.1% | -0.7% | 11% | 1% | 118 / 155 | 14.4 | 34 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +31.0% | -33.7% | 2026-11-20 | 1.25 | 586 | 50% | +19.5% | +0.0% | 14% | 1% | 153 / 194 | 20.8 | 34 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +29.9% | -31.7% | 2026-11-20 | 1.26 | 586 | 50% | +19.5% | +0.0% | 14% | 1% | 153 / 194 | 20.8 | 34 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +30.6% | -29.9% | 2026-11-20 | 1.26 | 599 | 49% | +17.2% | +0.0% | 13% | 1% | 123 / 178 | 19.4 | 34 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.3% | -29.2% | 2026-11-20 | 1.22 | 586 | 50% | +19.5% | +0.0% | 14% | 1% | 153 / 194 | 20.8 | 34 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.5% | -30.6% | 2019-03-06 | 1.10 | 586 | 50% | +19.5% | +0.0% | 14% | 1% | 153 / 194 | 20.8 | 34 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +27.1% | -29.2% | 2026-11-20 | 1.22 | 586 | 50% | +19.5% | +0.0% | 14% | 1% | 153 / 194 | 20.8 | 34 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +31.7% | -33.5% | 2020-03-18 | 1.23 | 586 | 50% | +19.5% | +0.0% | 14% | 1% | 153 / 194 | 20.8 | 34 |
| G15.U100.G67 | daily | Caution/Exit | drift | storm | +28.8% | -37.3% | 2026-11-23 | 1.24 | 1236 | 37% | +8.2% | -2.8% | 8% | 0% | 50 / 93 | 21.1 | 37 |
| G15.U100.G67 | daily | Caution/Exit | monthly EW | storm | +27.9% | -36.2% | 2026-11-23 | 1.24 | 1236 | 37% | +8.2% | -2.8% | 8% | 0% | 50 / 93 | 21.1 | 37 |
| G15.U100.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +28.6% | -33.0% | 2026-11-23 | 1.26 | 1081 | 39% | +9.0% | -2.4% | 8% | 0% | 70 / 102 | 20.1 | 37 |
| G15.U100.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.0% | -29.2% | 2026-11-20 | 1.25 | 725 | 44% | +11.9% | -2.2% | 12% | 1% | 100 / 142 | 18.9 | 37 |
| G15.U100.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.8% | -27.2% | 2026-11-20 | 1.28 | 725 | 44% | +11.9% | -2.2% | 12% | 1% | 100 / 142 | 18.9 | 37 |
| G15.U100.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.5% | -30.3% | 2026-11-23 | 1.23 | 647 | 43% | +10.8% | -2.6% | 12% | 0% | 101 / 142 | 16.8 | 37 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +30.6% | -27.9% | 2026-11-20 | 1.28 | 594 | 49% | +15.6% | -0.5% | 14% | 2% | 128 / 172 | 18.7 | 37 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +30.4% | -27.0% | 2026-11-20 | 1.32 | 594 | 49% | +15.6% | -0.5% | 14% | 2% | 128 / 172 | 18.7 | 37 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +30.3% | -27.8% | 2025-04-07 | 1.32 | 594 | 50% | +15.5% | -0.2% | 13% | 2% | 128 / 172 | 18.7 | 37 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.7% | -31.6% | 2026-11-23 | 1.22 | 559 | 47% | +12.5% | -1.7% | 12% | 1% | 119 / 161 | 16.5 | 37 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +26.8% | -26.4% | 2018-12-24 | 1.29 | 594 | 49% | +15.6% | -0.5% | 14% | 2% | 128 / 172 | 18.7 | 37 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +23.0% | -30.4% | 2019-03-06 | 1.17 | 594 | 49% | +15.6% | -0.5% | 14% | 2% | 128 / 172 | 18.7 | 37 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +27.4% | -31.2% | 2022-08-01 | 1.27 | 594 | 49% | +15.6% | -0.5% | 14% | 2% | 128 / 172 | 18.7 | 37 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +31.6% | -36.4% | 2022-08-01 | 1.25 | 594 | 49% | +15.6% | -0.5% | 14% | 2% | 128 / 172 | 18.7 | 37 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +35.7% | -26.8% | 2025-04-07 | 1.51 | 782 | 51% | +21.2% | +0.4% | 16% | 1% | 128 / 171 | 24.4 | 37 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +35.8% | -27.8% | 2025-04-07 | 1.52 | 782 | 51% | +20.8% | +1.3% | 16% | 1% | 128 / 171 | 24.4 | 37 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +45.6% | -32.3% | 2023-10-27 | 1.64 | 782 | 51% | +21.2% | +0.4% | 16% | 1% | 128 / 171 | 24.4 | 37 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +44.8% | -33.7% | 2023-10-27 | 1.62 | 782 | 51% | +20.8% | +1.3% | 16% | 1% | 128 / 171 | 24.4 | 37 |
| G15.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +30.5% | -30.0% | 2026-11-20 | 1.29 | 693 | 49% | +16.2% | -0.4% | 13% | 1% | 134 / 176 | 22.2 | 37 |
| G15.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +29.8% | -26.6% | 2025-04-07 | 1.32 | 693 | 49% | +16.2% | -0.4% | 13% | 1% | 134 / 176 | 22.2 | 37 |
| G15.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +28.3% | -28.8% | 2026-11-23 | 1.27 | 703 | 48% | +13.8% | -1.2% | 12% | 0% | 119 / 160 | 20.5 | 37 |
| G15.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +31.9% | -32.7% | 2026-11-23 | 1.27 | 554 | 48% | +14.1% | -0.8% | 12% | 1% | 118 / 160 | 16.2 | 37 |
| G15.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +30.9% | -28.8% | 2026-11-23 | 1.27 | 554 | 48% | +14.1% | -0.8% | 12% | 1% | 118 / 160 | 16.2 | 37 |
| G15.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +32.2% | -29.4% | 2019-01-14 | 1.31 | 521 | 50% | +13.8% | -0.2% | 12% | 1% | 117 / 157 | 15.0 | 37 |
| G15.U100.G67 | month-end | Caution/Exit | drift | storm | +30.3% | -30.3% | 2026-11-20 | 1.26 | 612 | 49% | +18.4% | -0.2% | 15% | 1% | 153 / 194 | 21.7 | 37 |
| G15.U100.G67 | month-end | Caution/Exit | monthly EW | storm | +29.6% | -27.9% | 2026-11-20 | 1.28 | 612 | 49% | +18.4% | -0.2% | 15% | 1% | 153 / 194 | 21.7 | 37 |
| G15.U100.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +29.9% | -29.3% | 2018-12-24 | 1.26 | 624 | 49% | +16.1% | -0.0% | 14% | 1% | 123 / 177 | 20.1 | 37 |
| G15.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.1% | -28.2% | 2018-12-24 | 1.25 | 612 | 49% | +18.4% | -0.2% | 15% | 1% | 153 / 194 | 21.7 | 37 |
| G15.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.4% | -32.5% | 2019-03-06 | 1.13 | 612 | 49% | +18.4% | -0.2% | 15% | 1% | 153 / 194 | 21.7 | 37 |
| G15.U100.G67 | month-end | Caution/Exit | monthly EW | trend half | +26.8% | -29.3% | 2018-12-24 | 1.24 | 612 | 49% | +18.4% | -0.2% | 15% | 1% | 153 / 194 | 21.7 | 37 |
| G15.U100.G67 | month-end | Caution/Exit | monthly EW | none | +31.0% | -32.6% | 2022-10-12 | 1.23 | 612 | 49% | +18.4% | -0.2% | 15% | 1% | 153 / 194 | 21.7 | 37 |
| G14.Q75.G67 | daily | Caution/Exit | drift | storm | +28.8% | -43.7% | 2026-11-23 | 1.20 | 1121 | 37% | +8.3% | -2.7% | 7% | 0% | 54 / 93 | 19.0 | 32 |
| G14.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +27.8% | -42.4% | 2026-11-23 | 1.19 | 1121 | 37% | +8.3% | -2.7% | 7% | 0% | 54 / 93 | 19.0 | 32 |
| G14.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +29.7% | -39.9% | 2026-11-23 | 1.24 | 974 | 40% | +9.0% | -2.2% | 7% | 0% | 72 / 102 | 18.0 | 32 |
| G14.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +31.7% | -32.6% | 2026-11-20 | 1.28 | 654 | 45% | +13.9% | -1.5% | 12% | 1% | 100 / 141 | 16.9 | 32 |
| G14.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +30.6% | -29.8% | 2026-11-20 | 1.29 | 654 | 45% | +13.9% | -1.5% | 12% | 1% | 100 / 141 | 16.9 | 32 |
| G14.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.8% | -29.9% | 2026-11-23 | 1.18 | 581 | 45% | +10.7% | -1.8% | 10% | 0% | 100 / 141 | 14.9 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +33.9% | -34.2% | 2026-11-20 | 1.31 | 532 | 49% | +18.8% | -0.3% | 13% | 2% | 128 / 172 | 16.7 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +32.4% | -30.4% | 2026-11-20 | 1.33 | 532 | 49% | +18.8% | -0.3% | 13% | 2% | 128 / 172 | 16.7 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +32.2% | -29.5% | 2026-11-20 | 1.32 | 532 | 49% | +18.6% | -0.6% | 13% | 2% | 128 / 172 | 16.7 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +29.2% | -33.7% | 2026-11-23 | 1.21 | 503 | 47% | +13.0% | -1.3% | 11% | 1% | 119 / 159 | 14.6 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +28.7% | -27.9% | 2026-11-20 | 1.30 | 532 | 49% | +18.8% | -0.3% | 13% | 2% | 128 / 172 | 16.7 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +24.6% | -32.3% | 2019-03-06 | 1.18 | 532 | 49% | +18.8% | -0.3% | 13% | 2% | 128 / 172 | 16.7 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +29.6% | -28.9% | 2018-12-24 | 1.30 | 532 | 49% | +18.8% | -0.3% | 13% | 2% | 128 / 172 | 16.7 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +34.6% | -33.8% | 2020-03-20 | 1.30 | 532 | 49% | +18.8% | -0.3% | 13% | 2% | 128 / 172 | 16.7 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +36.5% | -28.8% | 2026-11-20 | 1.51 | 721 | 51% | +24.1% | +0.6% | 16% | 1% | 132 / 172 | 22.6 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +36.8% | -29.5% | 2025-04-07 | 1.51 | 721 | 51% | +23.6% | +0.9% | 16% | 1% | 132 / 172 | 22.6 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +46.5% | -30.3% | 2023-10-26 | 1.64 | 721 | 51% | +24.1% | +0.6% | 16% | 1% | 132 / 172 | 22.6 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +46.4% | -31.0% | 2023-10-26 | 1.63 | 721 | 51% | +23.6% | +0.9% | 16% | 1% | 132 / 172 | 22.6 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +32.9% | -34.3% | 2026-11-20 | 1.31 | 633 | 49% | +18.2% | -0.4% | 12% | 2% | 133 / 174 | 20.1 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +31.4% | -30.3% | 2026-11-20 | 1.32 | 633 | 49% | +18.2% | -0.4% | 12% | 2% | 133 / 174 | 20.1 | 32 |
| G14.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +30.0% | -32.1% | 2026-11-23 | 1.26 | 641 | 48% | +14.2% | -0.7% | 11% | 1% | 120 / 159 | 18.6 | 32 |
| G14.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +29.4% | -39.2% | 2026-11-23 | 1.15 | 508 | 46% | +13.6% | -1.8% | 10% | 1% | 118 / 156 | 14.5 | 32 |
| G14.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +28.1% | -36.2% | 2026-11-23 | 1.14 | 508 | 46% | +13.6% | -1.8% | 10% | 1% | 118 / 156 | 14.5 | 32 |
| G14.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +29.5% | -37.2% | 2026-11-06 | 1.17 | 477 | 49% | +13.1% | -0.4% | 11% | 1% | 118 / 154 | 13.5 | 32 |
| G14.Q75.G67 | month-end | Caution/Exit | drift | storm | +31.5% | -35.7% | 2026-11-20 | 1.26 | 557 | 51% | +20.0% | +0.5% | 13% | 1% | 153 / 195 | 19.8 | 32 |
| G14.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +30.4% | -34.0% | 2026-11-20 | 1.27 | 557 | 51% | +20.0% | +0.5% | 13% | 1% | 153 / 195 | 19.8 | 32 |
| G14.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +30.9% | -32.9% | 2026-11-20 | 1.25 | 570 | 50% | +17.5% | +0.0% | 13% | 1% | 123 / 178 | 18.5 | 32 |
| G14.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.7% | -31.1% | 2026-11-20 | 1.23 | 557 | 51% | +20.0% | +0.5% | 13% | 1% | 153 / 195 | 19.8 | 32 |
| G14.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.8% | -31.4% | 2019-03-06 | 1.11 | 557 | 51% | +20.0% | +0.5% | 13% | 1% | 153 / 195 | 19.8 | 32 |
| G14.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +27.6% | -31.1% | 2026-11-20 | 1.23 | 557 | 51% | +20.0% | +0.5% | 13% | 1% | 153 / 195 | 19.8 | 32 |
| G14.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +32.4% | -34.0% | 2026-11-20 | 1.24 | 557 | 51% | +20.0% | +0.5% | 13% | 1% | 153 / 195 | 19.8 | 32 |
| G14.U100.G67 | daily | Caution/Exit | drift | storm | +28.0% | -38.9% | 2026-11-23 | 1.20 | 1174 | 36% | +7.9% | -3.0% | 7% | 0% | 50 / 92 | 19.7 | 34 |
| G14.U100.G67 | daily | Caution/Exit | monthly EW | storm | +27.0% | -37.9% | 2026-11-23 | 1.19 | 1174 | 36% | +7.9% | -3.0% | 7% | 0% | 50 / 92 | 19.7 | 34 |
| G14.U100.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +27.9% | -35.3% | 2026-11-23 | 1.22 | 1025 | 38% | +8.5% | -2.6% | 8% | 0% | 70 / 100 | 18.6 | 34 |
| G14.U100.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.1% | -30.8% | 2026-11-20 | 1.23 | 688 | 44% | +11.7% | -2.2% | 12% | 1% | 100 / 140 | 17.6 | 34 |
| G14.U100.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.8% | -27.8% | 2026-11-20 | 1.25 | 688 | 44% | +11.7% | -2.2% | 12% | 1% | 100 / 140 | 17.6 | 34 |
| G14.U100.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.8% | -29.5% | 2026-11-23 | 1.19 | 609 | 43% | +10.4% | -2.6% | 11% | 0% | 100 / 140 | 15.6 | 34 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +31.3% | -28.6% | 2026-11-20 | 1.28 | 562 | 49% | +15.7% | -0.4% | 14% | 2% | 127 / 171 | 17.6 | 34 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +31.0% | -27.0% | 2026-11-20 | 1.32 | 562 | 49% | +15.7% | -0.4% | 14% | 2% | 127 / 171 | 17.6 | 34 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +31.0% | -27.8% | 2025-04-07 | 1.32 | 562 | 49% | +15.6% | -0.3% | 13% | 2% | 127 / 171 | 17.6 | 34 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +28.2% | -31.5% | 2026-11-23 | 1.22 | 526 | 47% | +12.4% | -1.5% | 12% | 1% | 119 / 159 | 15.3 | 34 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +27.2% | -26.0% | 2018-12-24 | 1.28 | 562 | 49% | +15.7% | -0.4% | 14% | 2% | 127 / 171 | 17.6 | 34 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +23.2% | -30.8% | 2019-03-06 | 1.16 | 562 | 49% | +15.7% | -0.4% | 14% | 2% | 127 / 171 | 17.6 | 34 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +27.7% | -31.3% | 2022-08-01 | 1.26 | 562 | 49% | +15.7% | -0.4% | 14% | 2% | 127 / 171 | 17.6 | 34 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +32.2% | -36.5% | 2022-08-01 | 1.26 | 562 | 49% | +15.7% | -0.4% | 14% | 2% | 127 / 171 | 17.6 | 34 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +36.0% | -26.7% | 2025-04-07 | 1.51 | 753 | 51% | +21.5% | +0.4% | 16% | 1% | 126 / 170 | 23.4 | 34 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +36.2% | -27.8% | 2025-04-07 | 1.51 | 753 | 51% | +21.0% | +1.1% | 16% | 1% | 126 / 170 | 23.4 | 34 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +45.8% | -32.5% | 2023-10-27 | 1.63 | 753 | 51% | +21.5% | +0.4% | 16% | 1% | 126 / 170 | 23.4 | 34 |
| G14.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +45.1% | -33.9% | 2023-10-27 | 1.62 | 753 | 51% | +21.0% | +1.1% | 16% | 1% | 126 / 170 | 23.4 | 34 |
| G14.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +30.7% | -29.6% | 2026-11-20 | 1.28 | 659 | 48% | +15.6% | -0.8% | 13% | 2% | 131 / 172 | 20.7 | 34 |
| G14.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +29.8% | -27.0% | 2025-04-07 | 1.30 | 659 | 48% | +15.6% | -0.8% | 13% | 2% | 131 / 172 | 20.7 | 34 |
| G14.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +28.1% | -28.8% | 2026-11-23 | 1.25 | 666 | 47% | +13.1% | -1.4% | 12% | 0% | 118 / 157 | 19.1 | 34 |
| G14.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +32.0% | -30.4% | 2026-11-23 | 1.27 | 528 | 48% | +13.7% | -0.9% | 12% | 1% | 118 / 159 | 15.3 | 34 |
| G14.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +30.7% | -26.5% | 2026-11-23 | 1.26 | 528 | 48% | +13.7% | -0.9% | 12% | 1% | 118 / 159 | 15.3 | 34 |
| G14.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +31.7% | -29.0% | 2019-01-14 | 1.29 | 496 | 49% | +13.3% | -0.4% | 12% | 0% | 117 / 156 | 14.1 | 34 |
| G14.U100.G67 | month-end | Caution/Exit | drift | storm | +29.5% | -32.4% | 2026-11-20 | 1.22 | 579 | 49% | +17.9% | -0.3% | 14% | 1% | 152 / 192 | 20.3 | 34 |
| G14.U100.G67 | month-end | Caution/Exit | monthly EW | storm | +28.7% | -29.9% | 2026-11-20 | 1.23 | 579 | 49% | +17.9% | -0.3% | 14% | 1% | 152 / 192 | 20.3 | 34 |
| G14.U100.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.8% | -28.5% | 2026-11-20 | 1.21 | 588 | 48% | +15.6% | -0.5% | 13% | 1% | 123 / 175 | 18.8 | 34 |
| G14.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.3% | -27.8% | 2018-12-24 | 1.20 | 579 | 49% | +17.9% | -0.3% | 14% | 1% | 152 / 192 | 20.3 | 34 |
| G14.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.6% | -32.4% | 2019-03-06 | 1.09 | 579 | 49% | +17.9% | -0.3% | 14% | 1% | 152 / 192 | 20.3 | 34 |
| G14.U100.G67 | month-end | Caution/Exit | monthly EW | trend half | +25.9% | -29.7% | 2022-10-12 | 1.19 | 579 | 49% | +17.9% | -0.3% | 14% | 1% | 152 / 192 | 20.3 | 34 |
| G14.U100.G67 | month-end | Caution/Exit | monthly EW | none | +30.0% | -33.1% | 2022-10-12 | 1.19 | 579 | 49% | +17.9% | -0.3% | 14% | 1% | 152 / 192 | 20.3 | 34 |
| G13.Q75.G67 | daily | Caution/Exit | drift | storm | +28.2% | -43.7% | 2026-11-23 | 1.17 | 1070 | 36% | +7.9% | -2.9% | 7% | 0% | 52 / 92 | 17.9 | 30 |
| G13.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +27.1% | -42.4% | 2026-11-23 | 1.16 | 1070 | 36% | +7.9% | -2.9% | 7% | 0% | 52 / 92 | 17.9 | 30 |
| G13.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +29.2% | -40.8% | 2026-11-25 | 1.22 | 926 | 39% | +8.7% | -2.3% | 8% | 0% | 71 / 101 | 17.0 | 30 |
| G13.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +32.1% | -31.5% | 2026-11-20 | 1.28 | 618 | 45% | +14.2% | -1.8% | 12% | 0% | 100 / 141 | 15.9 | 30 |
| G13.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +30.8% | -28.5% | 2025-04-07 | 1.28 | 618 | 45% | +14.2% | -1.8% | 12% | 0% | 100 / 141 | 15.9 | 30 |
| G13.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.7% | -29.6% | 2025-04-07 | 1.16 | 547 | 44% | +10.9% | -2.1% | 11% | 0% | 100 / 141 | 14.0 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +33.8% | -32.6% | 2026-11-20 | 1.30 | 502 | 49% | +18.7% | -0.5% | 14% | 2% | 128 / 173 | 15.9 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +32.4% | -28.6% | 2026-11-20 | 1.32 | 502 | 49% | +18.7% | -0.5% | 14% | 2% | 128 / 173 | 15.9 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +32.4% | -28.9% | 2025-04-07 | 1.32 | 502 | 48% | +18.7% | -1.1% | 14% | 2% | 128 / 173 | 15.9 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +29.1% | -31.6% | 2026-11-23 | 1.19 | 474 | 47% | +13.3% | -1.5% | 12% | 1% | 119 / 160 | 13.9 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +28.6% | -27.7% | 2018-12-24 | 1.29 | 502 | 49% | +18.7% | -0.5% | 14% | 2% | 128 / 173 | 15.9 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +24.6% | -32.3% | 2019-03-06 | 1.17 | 502 | 49% | +18.7% | -0.5% | 14% | 2% | 128 / 173 | 15.9 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +29.7% | -28.9% | 2018-12-24 | 1.29 | 502 | 49% | +18.7% | -0.5% | 14% | 2% | 128 / 173 | 15.9 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +34.7% | -33.8% | 2020-03-20 | 1.30 | 502 | 49% | +18.7% | -0.5% | 14% | 2% | 128 / 173 | 15.9 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +37.0% | -28.6% | 2026-11-20 | 1.51 | 690 | 52% | +24.3% | +0.7% | 16% | 1% | 134 / 173 | 21.8 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +37.4% | -29.5% | 2025-04-07 | 1.52 | 690 | 51% | +23.9% | +1.4% | 16% | 1% | 134 / 173 | 21.8 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +46.7% | -30.7% | 2023-10-26 | 1.63 | 690 | 52% | +24.3% | +0.7% | 16% | 1% | 134 / 173 | 21.8 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +46.8% | -31.4% | 2023-10-26 | 1.63 | 690 | 51% | +23.9% | +1.4% | 16% | 1% | 134 / 173 | 21.8 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +32.6% | -32.6% | 2026-11-20 | 1.30 | 608 | 49% | +17.3% | -0.5% | 12% | 2% | 132 / 174 | 19.3 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +31.3% | -28.6% | 2026-11-20 | 1.31 | 608 | 49% | +17.3% | -0.5% | 12% | 2% | 132 / 174 | 19.3 | 30 |
| G13.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +29.7% | -30.3% | 2026-11-23 | 1.25 | 615 | 48% | +13.7% | -0.7% | 11% | 1% | 120 / 159 | 17.8 | 30 |
| G13.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +28.8% | -38.4% | 2026-11-20 | 1.13 | 482 | 45% | +13.0% | -2.1% | 11% | 1% | 118 / 156 | 13.7 | 30 |
| G13.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +27.7% | -35.4% | 2026-11-20 | 1.12 | 482 | 45% | +13.0% | -2.1% | 11% | 1% | 118 / 156 | 13.7 | 30 |
| G13.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +29.6% | -36.1% | 2026-11-06 | 1.17 | 451 | 49% | +12.9% | -0.5% | 11% | 1% | 118 / 154 | 12.7 | 30 |
| G13.Q75.G67 | month-end | Caution/Exit | drift | storm | +31.8% | -35.2% | 2026-11-20 | 1.26 | 533 | 51% | +19.9% | +0.2% | 14% | 1% | 153 / 196 | 19.0 | 30 |
| G13.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +30.6% | -33.5% | 2026-11-20 | 1.26 | 533 | 51% | +19.9% | +0.2% | 14% | 1% | 153 / 196 | 19.0 | 30 |
| G13.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +30.7% | -33.2% | 2026-11-20 | 1.23 | 541 | 49% | +17.2% | +0.0% | 13% | 1% | 123 / 178 | 17.6 | 30 |
| G13.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +27.0% | -30.7% | 2026-11-20 | 1.23 | 533 | 51% | +19.9% | +0.2% | 14% | 1% | 153 / 196 | 19.0 | 30 |
| G13.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +23.2% | -30.6% | 2026-11-05 | 1.11 | 533 | 51% | +19.9% | +0.2% | 14% | 1% | 153 / 196 | 19.0 | 30 |
| G13.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +27.9% | -30.7% | 2026-11-20 | 1.23 | 533 | 51% | +19.9% | +0.2% | 14% | 1% | 153 / 196 | 19.0 | 30 |
| G13.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +32.7% | -33.5% | 2026-11-20 | 1.24 | 533 | 51% | +19.9% | +0.2% | 14% | 1% | 153 / 196 | 19.0 | 30 |
| G13.U100.G67 | daily | Caution/Exit | drift | storm | +27.9% | -39.5% | 2026-11-23 | 1.18 | 1096 | 36% | +7.8% | -3.1% | 7% | 0% | 53 / 92 | 18.4 | 32 |
| G13.U100.G67 | daily | Caution/Exit | monthly EW | storm | +27.0% | -38.5% | 2026-11-23 | 1.17 | 1096 | 36% | +7.8% | -3.1% | 7% | 0% | 53 / 92 | 18.4 | 32 |
| G13.U100.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +28.0% | -36.5% | 2026-11-25 | 1.21 | 956 | 38% | +8.4% | -2.6% | 8% | 0% | 71 / 100 | 17.4 | 32 |
| G13.U100.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.8% | -31.5% | 2026-11-20 | 1.20 | 640 | 43% | +11.8% | -2.3% | 12% | 0% | 99 / 138 | 16.1 | 32 |
| G13.U100.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.5% | -28.5% | 2026-11-20 | 1.22 | 640 | 43% | +11.8% | -2.3% | 12% | 0% | 99 / 138 | 16.1 | 32 |
| G13.U100.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.8% | -31.4% | 2026-11-20 | 1.12 | 564 | 43% | +10.3% | -2.8% | 11% | 0% | 99 / 138 | 14.2 | 32 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +30.8% | -29.1% | 2026-11-20 | 1.24 | 524 | 50% | +15.8% | -0.2% | 13% | 2% | 126 / 168 | 16.1 | 32 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +30.3% | -26.4% | 2023-02-22 | 1.27 | 524 | 50% | +15.8% | -0.2% | 13% | 2% | 126 / 168 | 16.1 | 32 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +30.4% | -27.9% | 2025-04-07 | 1.27 | 524 | 50% | +15.8% | -0.2% | 13% | 2% | 126 / 168 | 16.1 | 32 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.9% | -34.0% | 2026-11-20 | 1.15 | 489 | 47% | +12.3% | -1.4% | 12% | 1% | 118 / 156 | 14.0 | 32 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +26.5% | -27.2% | 2018-12-24 | 1.23 | 524 | 50% | +15.8% | -0.2% | 13% | 2% | 126 / 168 | 16.1 | 32 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +22.4% | -32.4% | 2019-03-06 | 1.10 | 524 | 50% | +15.8% | -0.2% | 13% | 2% | 126 / 168 | 16.1 | 32 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +27.4% | -29.4% | 2022-08-01 | 1.23 | 524 | 50% | +15.8% | -0.2% | 13% | 2% | 126 / 168 | 16.1 | 32 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +32.3% | -32.0% | 2022-08-01 | 1.24 | 524 | 50% | +15.8% | -0.2% | 13% | 2% | 126 / 168 | 16.1 | 32 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +35.8% | -26.5% | 2025-04-07 | 1.48 | 717 | 51% | +21.9% | +0.7% | 16% | 1% | 126 / 168 | 22.1 | 32 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +36.2% | -28.0% | 2025-04-07 | 1.49 | 717 | 51% | +21.3% | +1.4% | 16% | 1% | 126 / 168 | 22.1 | 32 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +45.7% | -33.5% | 2023-10-27 | 1.60 | 717 | 51% | +21.9% | +0.7% | 16% | 1% | 126 / 168 | 22.1 | 32 |
| G13.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +45.1% | -34.9% | 2023-10-27 | 1.59 | 717 | 51% | +21.3% | +1.4% | 16% | 1% | 126 / 168 | 22.1 | 32 |
| G13.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +30.3% | -30.4% | 2026-11-20 | 1.25 | 623 | 49% | +15.5% | -0.4% | 13% | 1% | 131 / 172 | 19.6 | 32 |
| G13.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +29.8% | -26.4% | 2026-11-20 | 1.28 | 623 | 49% | +15.5% | -0.4% | 13% | 1% | 131 / 172 | 19.6 | 32 |
| G13.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +27.8% | -32.1% | 2026-11-20 | 1.21 | 629 | 48% | +13.1% | -1.2% | 11% | 1% | 119 / 157 | 18.0 | 32 |
| G13.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +30.1% | -30.4% | 2026-11-23 | 1.19 | 497 | 48% | +13.0% | -1.0% | 11% | 1% | 118 / 157 | 14.3 | 32 |
| G13.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +29.2% | -27.0% | 2023-02-24 | 1.18 | 497 | 48% | +13.0% | -1.0% | 11% | 1% | 118 / 157 | 14.3 | 32 |
| G13.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +30.3% | -28.0% | 2019-01-14 | 1.21 | 465 | 49% | +12.8% | -0.5% | 11% | 0% | 118 / 155 | 13.2 | 32 |
| G13.U100.G67 | month-end | Caution/Exit | drift | storm | +30.2% | -33.5% | 2026-11-20 | 1.23 | 551 | 49% | +18.1% | -0.2% | 14% | 1% | 152 / 192 | 19.3 | 32 |
| G13.U100.G67 | month-end | Caution/Exit | monthly EW | storm | +29.5% | -31.2% | 2026-11-20 | 1.25 | 551 | 49% | +18.1% | -0.2% | 14% | 1% | 152 / 192 | 19.3 | 32 |
| G13.U100.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +29.2% | -29.8% | 2026-11-20 | 1.21 | 557 | 48% | +15.7% | -0.5% | 13% | 1% | 123 / 175 | 17.8 | 32 |
| G13.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.0% | -28.4% | 2026-11-20 | 1.21 | 551 | 49% | +18.1% | -0.2% | 14% | 1% | 152 / 192 | 19.3 | 32 |
| G13.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.2% | -31.9% | 2019-03-06 | 1.10 | 551 | 49% | +18.1% | -0.2% | 14% | 1% | 152 / 192 | 19.3 | 32 |
| G13.U100.G67 | month-end | Caution/Exit | monthly EW | trend half | +26.8% | -29.4% | 2022-10-12 | 1.21 | 551 | 49% | +18.1% | -0.2% | 14% | 1% | 152 / 192 | 19.3 | 32 |
| G13.U100.G67 | month-end | Caution/Exit | monthly EW | none | +31.2% | -31.7% | 2022-10-12 | 1.21 | 551 | 49% | +18.1% | -0.2% | 14% | 1% | 152 / 192 | 19.3 | 32 |
| G12.Q75.G67 | daily | Caution/Exit | drift | storm | +29.7% | -48.1% | 2026-11-20 | 1.19 | 994 | 36% | +8.4% | -2.9% | 8% | 0% | 51 / 91 | 16.6 | 28 |
| G12.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +28.4% | -46.9% | 2026-11-20 | 1.18 | 994 | 36% | +8.4% | -2.9% | 8% | 0% | 51 / 91 | 16.6 | 28 |
| G12.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +30.1% | -46.5% | 2026-11-20 | 1.22 | 850 | 39% | +9.3% | -2.4% | 8% | 0% | 70 / 100 | 15.8 | 28 |
| G12.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +32.9% | -32.6% | 2026-11-20 | 1.28 | 578 | 44% | +14.8% | -2.1% | 13% | 1% | 98 / 139 | 15.0 | 28 |
| G12.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +31.4% | -30.6% | 2023-02-21 | 1.28 | 578 | 44% | +14.8% | -2.1% | 13% | 1% | 98 / 139 | 15.0 | 28 |
| G12.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +28.4% | -30.9% | 2026-11-20 | 1.17 | 505 | 43% | +11.3% | -2.9% | 11% | 0% | 99 / 140 | 13.1 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +34.4% | -35.0% | 2026-11-20 | 1.30 | 469 | 48% | +19.5% | -0.8% | 15% | 2% | 128 / 172 | 15.1 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +32.9% | -30.9% | 2026-11-20 | 1.31 | 469 | 48% | +19.5% | -0.8% | 15% | 2% | 128 / 172 | 15.1 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +33.0% | -29.9% | 2026-11-20 | 1.31 | 469 | 48% | +19.5% | -1.2% | 14% | 2% | 128 / 172 | 15.1 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +29.3% | -37.2% | 2026-11-20 | 1.18 | 437 | 46% | +14.0% | -2.2% | 13% | 1% | 119 / 159 | 13.0 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +29.1% | -28.6% | 2026-11-05 | 1.28 | 469 | 48% | +19.5% | -0.8% | 15% | 2% | 128 / 172 | 15.1 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +25.0% | -32.4% | 2019-03-06 | 1.16 | 469 | 48% | +19.5% | -0.8% | 15% | 2% | 128 / 172 | 15.1 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +29.1% | -32.7% | 2022-06-23 | 1.24 | 469 | 48% | +19.5% | -0.8% | 15% | 2% | 128 / 172 | 15.1 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +33.6% | -35.4% | 2022-06-23 | 1.25 | 469 | 48% | +19.5% | -0.8% | 15% | 2% | 128 / 172 | 15.1 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +36.8% | -30.6% | 2026-11-20 | 1.49 | 659 | 51% | +25.2% | +0.5% | 17% | 2% | 135 / 173 | 21.3 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +37.4% | -30.0% | 2026-11-20 | 1.51 | 659 | 50% | +24.7% | +0.9% | 17% | 1% | 135 / 173 | 21.3 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +46.6% | -31.2% | 2023-10-26 | 1.62 | 659 | 51% | +25.2% | +0.5% | 17% | 2% | 135 / 173 | 21.3 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +46.9% | -31.1% | 2023-10-26 | 1.62 | 659 | 50% | +24.7% | +0.9% | 17% | 1% | 135 / 173 | 21.3 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +33.5% | -36.0% | 2026-11-20 | 1.30 | 561 | 48% | +18.0% | -1.2% | 13% | 2% | 132 / 174 | 17.9 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +31.9% | -32.1% | 2026-11-20 | 1.30 | 561 | 48% | +18.0% | -1.2% | 13% | 2% | 132 / 174 | 17.9 | 28 |
| G12.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +30.2% | -36.2% | 2026-11-20 | 1.24 | 562 | 47% | +14.6% | -1.4% | 12% | 1% | 120 / 159 | 16.4 | 28 |
| G12.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +29.8% | -37.7% | 2026-11-20 | 1.15 | 451 | 45% | +14.2% | -2.7% | 12% | 1% | 117 / 157 | 13.3 | 28 |
| G12.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +28.5% | -35.2% | 2026-11-05 | 1.14 | 451 | 45% | +14.2% | -2.7% | 12% | 1% | 117 / 157 | 13.3 | 28 |
| G12.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +30.2% | -36.9% | 2026-11-05 | 1.17 | 421 | 48% | +14.0% | -0.9% | 12% | 1% | 118 / 156 | 12.3 | 28 |
| G12.Q75.G67 | month-end | Caution/Exit | drift | storm | +32.6% | -36.7% | 2026-11-20 | 1.26 | 501 | 51% | +20.4% | +0.5% | 14% | 2% | 153 / 194 | 17.9 | 28 |
| G12.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +31.1% | -35.3% | 2026-11-20 | 1.26 | 501 | 51% | +20.4% | +0.5% | 14% | 2% | 153 / 194 | 17.9 | 28 |
| G12.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +30.9% | -35.2% | 2026-11-20 | 1.23 | 508 | 50% | +17.6% | +0.0% | 13% | 1% | 124 / 178 | 16.6 | 28 |
| G12.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +27.4% | -32.6% | 2026-11-20 | 1.22 | 501 | 51% | +20.4% | +0.5% | 14% | 2% | 153 / 194 | 17.9 | 28 |
| G12.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +23.5% | -32.4% | 2026-11-05 | 1.11 | 501 | 51% | +20.4% | +0.5% | 14% | 2% | 153 / 194 | 17.9 | 28 |
| G12.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +27.7% | -33.1% | 2022-10-12 | 1.20 | 501 | 51% | +20.4% | +0.5% | 14% | 2% | 153 / 194 | 17.9 | 28 |
| G12.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +32.1% | -36.0% | 2022-10-12 | 1.20 | 501 | 51% | +20.4% | +0.5% | 14% | 2% | 153 / 194 | 17.9 | 28 |
| G12.U100.G67 | daily | Caution/Exit | drift | storm | +28.6% | -44.1% | 2026-11-20 | 1.19 | 1024 | 36% | +7.9% | -3.2% | 7% | 0% | 50 / 91 | 17.2 | 30 |
| G12.U100.G67 | daily | Caution/Exit | monthly EW | storm | +27.7% | -42.7% | 2026-11-20 | 1.18 | 1024 | 36% | +7.9% | -3.2% | 7% | 0% | 50 / 91 | 17.2 | 30 |
| G12.U100.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +28.0% | -42.9% | 2026-11-20 | 1.19 | 886 | 38% | +8.7% | -2.6% | 8% | 0% | 70 / 100 | 16.2 | 30 |
| G12.U100.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +30.7% | -31.7% | 2026-11-20 | 1.24 | 594 | 44% | +12.7% | -2.1% | 12% | 1% | 98 / 139 | 15.2 | 30 |
| G12.U100.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +30.5% | -29.8% | 2023-02-22 | 1.27 | 594 | 44% | +12.7% | -2.1% | 12% | 1% | 98 / 139 | 15.2 | 30 |
| G12.U100.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.7% | -30.9% | 2026-11-20 | 1.17 | 523 | 43% | +11.0% | -2.8% | 11% | 0% | 99 / 139 | 13.4 | 30 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +32.6% | -30.2% | 2026-11-20 | 1.28 | 490 | 50% | +16.8% | +0.2% | 14% | 2% | 126 / 169 | 15.4 | 30 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +32.1% | -28.2% | 2023-02-22 | 1.32 | 490 | 50% | +16.8% | +0.2% | 14% | 2% | 126 / 169 | 15.4 | 30 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +31.8% | -29.4% | 2023-02-22 | 1.30 | 490 | 50% | +16.7% | +0.3% | 13% | 1% | 126 / 169 | 15.4 | 30 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +28.5% | -34.3% | 2026-11-20 | 1.19 | 456 | 47% | +12.8% | -1.7% | 12% | 1% | 116 / 157 | 13.3 | 30 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +28.3% | -28.2% | 2023-02-22 | 1.28 | 490 | 50% | +16.8% | +0.2% | 14% | 2% | 126 / 169 | 15.4 | 30 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +24.3% | -32.4% | 2019-03-06 | 1.16 | 490 | 50% | +16.8% | +0.2% | 14% | 2% | 126 / 169 | 15.4 | 30 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +28.2% | -37.1% | 2022-07-18 | 1.24 | 490 | 50% | +16.8% | +0.2% | 14% | 2% | 126 / 169 | 15.4 | 30 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +32.1% | -44.4% | 2022-07-18 | 1.21 | 490 | 50% | +16.8% | +0.2% | 14% | 2% | 126 / 169 | 15.4 | 30 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +36.4% | -27.0% | 2025-04-07 | 1.49 | 686 | 52% | +22.7% | +1.3% | 16% | 1% | 128 / 170 | 21.6 | 30 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +36.5% | -28.6% | 2025-04-07 | 1.49 | 686 | 52% | +22.1% | +1.6% | 16% | 1% | 128 / 170 | 21.6 | 30 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +46.3% | -32.5% | 2023-10-26 | 1.62 | 686 | 52% | +22.7% | +1.3% | 16% | 1% | 128 / 170 | 21.6 | 30 |
| G12.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +45.2% | -34.0% | 2023-10-26 | 1.59 | 686 | 52% | +22.1% | +1.6% | 16% | 1% | 128 / 170 | 21.6 | 30 |
| G12.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +31.3% | -30.5% | 2026-11-20 | 1.27 | 581 | 50% | +15.9% | -0.3% | 13% | 2% | 131 / 172 | 18.3 | 30 |
| G12.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +30.6% | -26.6% | 2025-04-07 | 1.29 | 581 | 50% | +15.9% | -0.3% | 13% | 2% | 131 / 172 | 18.3 | 30 |
| G12.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +28.5% | -31.8% | 2026-11-20 | 1.22 | 583 | 48% | +13.5% | -1.2% | 12% | 1% | 119 / 157 | 16.8 | 30 |
| G12.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +31.9% | -35.0% | 2026-11-20 | 1.22 | 454 | 48% | +14.0% | -0.8% | 12% | 1% | 118 / 158 | 13.2 | 30 |
| G12.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +31.2% | -31.2% | 2026-11-20 | 1.23 | 454 | 48% | +14.0% | -0.8% | 12% | 1% | 118 / 158 | 13.2 | 30 |
| G12.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +31.6% | -33.6% | 2026-11-20 | 1.24 | 424 | 50% | +13.8% | -0.2% | 12% | 0% | 118 / 156 | 12.2 | 30 |
| G12.U100.G67 | month-end | Caution/Exit | drift | storm | +29.9% | -33.7% | 2026-11-20 | 1.21 | 518 | 50% | +18.0% | -0.0% | 13% | 1% | 152 / 192 | 18.2 | 30 |
| G12.U100.G67 | month-end | Caution/Exit | monthly EW | storm | +29.1% | -31.4% | 2026-11-20 | 1.23 | 518 | 50% | +18.0% | -0.0% | 13% | 1% | 152 / 192 | 18.2 | 30 |
| G12.U100.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.9% | -29.8% | 2026-11-20 | 1.20 | 522 | 48% | +15.6% | -0.4% | 13% | 1% | 123 / 175 | 16.7 | 30 |
| G12.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.7% | -28.6% | 2026-11-20 | 1.19 | 518 | 50% | +18.0% | -0.0% | 13% | 1% | 152 / 192 | 18.2 | 30 |
| G12.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.0% | -31.9% | 2019-03-06 | 1.08 | 518 | 50% | +18.0% | -0.0% | 13% | 1% | 152 / 192 | 18.2 | 30 |
| G12.U100.G67 | month-end | Caution/Exit | monthly EW | trend half | +26.0% | -36.1% | 2022-10-12 | 1.17 | 518 | 50% | +18.0% | -0.0% | 13% | 1% | 152 / 192 | 18.2 | 30 |
| G12.U100.G67 | month-end | Caution/Exit | monthly EW | none | +29.9% | -41.9% | 2022-10-12 | 1.16 | 518 | 50% | +18.0% | -0.0% | 13% | 1% | 152 / 192 | 18.2 | 30 |
| G11.Q75.G67 | daily | Caution/Exit | drift | storm | +29.3% | -50.0% | 2026-11-23 | 1.18 | 936 | 37% | +8.5% | -2.8% | 8% | 0% | 51 / 91 | 15.7 | 26 |
| G11.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +28.1% | -48.8% | 2026-11-23 | 1.17 | 936 | 37% | +8.5% | -2.8% | 8% | 0% | 51 / 91 | 15.7 | 26 |
| G11.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +30.5% | -45.4% | 2026-11-05 | 1.22 | 802 | 39% | +9.3% | -2.3% | 8% | 0% | 70 / 100 | 14.9 | 26 |
| G11.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +31.8% | -33.4% | 2026-11-05 | 1.24 | 549 | 43% | +14.2% | -2.7% | 13% | 1% | 97 / 139 | 14.1 | 26 |
| G11.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +30.6% | -30.7% | 2026-11-05 | 1.24 | 549 | 43% | +14.2% | -2.7% | 13% | 1% | 97 / 139 | 14.1 | 26 |
| G11.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.2% | -31.7% | 2026-11-05 | 1.12 | 482 | 43% | +11.1% | -3.2% | 12% | 0% | 98 / 139 | 12.5 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +32.6% | -32.8% | 2026-11-20 | 1.25 | 444 | 47% | +18.1% | -1.6% | 14% | 2% | 128 / 171 | 14.2 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +31.9% | -29.5% | 2026-11-20 | 1.28 | 444 | 47% | +18.1% | -1.6% | 14% | 2% | 128 / 171 | 14.2 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +32.2% | -29.4% | 2023-02-22 | 1.29 | 444 | 47% | +18.2% | -1.3% | 14% | 2% | 128 / 171 | 14.2 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.7% | -36.4% | 2026-12-18 | 1.13 | 412 | 44% | +13.5% | -2.7% | 13% | 1% | 119 / 159 | 12.2 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +28.4% | -27.7% | 2023-02-22 | 1.25 | 444 | 47% | +18.1% | -1.6% | 14% | 2% | 128 / 171 | 14.2 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +24.6% | -32.4% | 2019-03-06 | 1.14 | 444 | 47% | +18.1% | -1.6% | 14% | 2% | 128 / 171 | 14.2 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +28.4% | -32.7% | 2022-06-23 | 1.22 | 444 | 47% | +18.1% | -1.6% | 14% | 2% | 128 / 171 | 14.2 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +32.7% | -35.4% | 2022-06-23 | 1.22 | 444 | 47% | +18.1% | -1.6% | 14% | 2% | 128 / 171 | 14.2 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +36.5% | -28.8% | 2026-11-20 | 1.49 | 635 | 51% | +24.5% | +0.3% | 17% | 2% | 137 / 173 | 20.5 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +37.2% | -29.4% | 2025-04-07 | 1.50 | 635 | 50% | +24.0% | +0.7% | 17% | 2% | 137 / 173 | 20.5 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +45.9% | -31.2% | 2023-10-26 | 1.60 | 635 | 51% | +24.5% | +0.3% | 17% | 2% | 137 / 173 | 20.5 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +46.3% | -31.1% | 2023-10-26 | 1.61 | 635 | 50% | +24.0% | +0.7% | 17% | 2% | 137 / 173 | 20.5 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +31.9% | -34.9% | 2026-11-20 | 1.25 | 529 | 47% | +17.2% | -1.4% | 14% | 3% | 133 / 173 | 16.9 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +30.7% | -31.7% | 2026-11-20 | 1.26 | 529 | 47% | +17.2% | -1.4% | 14% | 3% | 133 / 173 | 16.9 | 26 |
| G11.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +30.0% | -36.7% | 2026-12-31 | 1.22 | 528 | 47% | +14.7% | -1.8% | 12% | 1% | 122 / 159 | 15.4 | 26 |
| G11.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +30.1% | -38.9% | 2026-11-20 | 1.14 | 429 | 45% | +14.4% | -2.3% | 12% | 1% | 117 / 158 | 12.7 | 26 |
| G11.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +28.9% | -37.2% | 2026-11-20 | 1.12 | 429 | 45% | +14.4% | -2.3% | 12% | 1% | 117 / 158 | 12.7 | 26 |
| G11.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +30.8% | -35.3% | 2026-11-05 | 1.17 | 400 | 48% | +14.2% | -0.6% | 12% | 1% | 118 / 157 | 11.8 | 26 |
| G11.Q75.G67 | month-end | Caution/Exit | drift | storm | +32.4% | -35.9% | 2026-11-20 | 1.25 | 469 | 50% | +20.5% | +0.1% | 14% | 2% | 153 / 194 | 16.7 | 26 |
| G11.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +31.0% | -34.6% | 2026-11-20 | 1.25 | 469 | 50% | +20.5% | +0.1% | 14% | 2% | 153 / 194 | 16.7 | 26 |
| G11.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +31.1% | -34.6% | 2026-11-20 | 1.22 | 476 | 49% | +18.1% | -0.4% | 14% | 1% | 124 / 177 | 15.4 | 26 |
| G11.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +27.3% | -31.9% | 2026-11-20 | 1.21 | 469 | 50% | +20.5% | +0.1% | 14% | 2% | 153 / 194 | 16.7 | 26 |
| G11.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +23.4% | -31.8% | 2019-03-06 | 1.09 | 469 | 50% | +20.5% | +0.1% | 14% | 2% | 153 / 194 | 16.7 | 26 |
| G11.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +27.4% | -34.8% | 2022-10-12 | 1.18 | 469 | 50% | +20.5% | +0.1% | 14% | 2% | 153 / 194 | 16.7 | 26 |
| G11.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +31.9% | -37.2% | 2022-10-12 | 1.18 | 469 | 50% | +20.5% | +0.1% | 14% | 2% | 153 / 194 | 16.7 | 26 |
| G11.U100.G67 | daily | Caution/Exit | drift | storm | +28.0% | -48.4% | 2026-11-23 | 1.15 | 955 | 36% | +8.0% | -3.1% | 7% | 0% | 51 / 92 | 16.1 | 27 |
| G11.U100.G67 | daily | Caution/Exit | monthly EW | storm | +27.4% | -46.9% | 2026-11-23 | 1.16 | 955 | 36% | +8.0% | -3.1% | 7% | 0% | 51 / 92 | 16.1 | 27 |
| G11.U100.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +27.2% | -50.7% | 2026-11-16 | 1.13 | 820 | 38% | +8.9% | -2.6% | 8% | 0% | 71 / 101 | 15.2 | 27 |
| G11.U100.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +30.9% | -34.4% | 2026-11-05 | 1.24 | 551 | 44% | +12.8% | -2.6% | 13% | 1% | 99 / 141 | 14.2 | 27 |
| G11.U100.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +30.7% | -31.6% | 2026-11-05 | 1.27 | 551 | 44% | +12.8% | -2.6% | 13% | 1% | 99 / 141 | 14.2 | 27 |
| G11.U100.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.4% | -31.7% | 2026-11-05 | 1.16 | 483 | 43% | +11.1% | -3.1% | 12% | 0% | 99 / 141 | 12.5 | 27 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +33.1% | -32.7% | 2026-11-20 | 1.29 | 452 | 50% | +17.4% | +0.1% | 15% | 2% | 128 / 173 | 14.5 | 27 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +32.7% | -29.1% | 2026-11-20 | 1.33 | 452 | 50% | +17.4% | +0.1% | 15% | 2% | 128 / 173 | 14.5 | 27 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +32.4% | -29.4% | 2023-02-22 | 1.32 | 452 | 50% | +17.3% | -0.2% | 14% | 2% | 128 / 173 | 14.5 | 27 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +28.8% | -35.0% | 2026-12-18 | 1.19 | 420 | 46% | +13.2% | -1.9% | 13% | 1% | 119 / 159 | 12.4 | 27 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +28.7% | -28.1% | 2023-02-22 | 1.29 | 452 | 50% | +17.4% | +0.1% | 15% | 2% | 128 / 173 | 14.5 | 27 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +24.5% | -32.4% | 2019-03-06 | 1.16 | 452 | 50% | +17.4% | +0.1% | 15% | 2% | 128 / 173 | 14.5 | 27 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +28.6% | -36.8% | 2022-07-18 | 1.24 | 452 | 50% | +17.4% | +0.1% | 15% | 2% | 128 / 173 | 14.5 | 27 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +32.9% | -42.9% | 2022-07-18 | 1.22 | 452 | 50% | +17.4% | +0.1% | 15% | 2% | 128 / 173 | 14.5 | 27 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +37.3% | -28.5% | 2026-11-20 | 1.52 | 648 | 52% | +23.6% | +1.6% | 17% | 1% | 134 / 172 | 20.7 | 27 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +37.3% | -28.6% | 2025-04-07 | 1.51 | 648 | 52% | +23.0% | +2.1% | 17% | 1% | 134 / 172 | 20.7 | 27 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +47.4% | -33.1% | 2023-10-26 | 1.64 | 648 | 52% | +23.6% | +1.6% | 17% | 1% | 134 / 172 | 20.7 | 27 |
| G11.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +46.2% | -34.9% | 2023-10-26 | 1.61 | 648 | 52% | +23.0% | +2.1% | 17% | 1% | 134 / 172 | 20.7 | 27 |
| G11.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +31.0% | -33.1% | 2026-11-20 | 1.25 | 537 | 49% | +16.4% | -0.3% | 13% | 2% | 132 / 175 | 17.2 | 27 |
| G11.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +30.2% | -29.1% | 2026-11-20 | 1.27 | 537 | 49% | +16.4% | -0.3% | 13% | 2% | 132 / 175 | 17.2 | 27 |
| G11.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +27.6% | -35.8% | 2026-12-22 | 1.17 | 540 | 48% | +13.8% | -1.3% | 12% | 1% | 119 / 159 | 15.8 | 27 |
| G11.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +30.7% | -37.3% | 2026-11-20 | 1.18 | 426 | 48% | +13.3% | -1.6% | 11% | 1% | 118 / 159 | 12.5 | 27 |
| G11.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +30.2% | -33.4% | 2026-11-20 | 1.20 | 426 | 48% | +13.3% | -1.6% | 11% | 1% | 118 / 159 | 12.5 | 27 |
| G11.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +30.0% | -36.3% | 2026-11-20 | 1.18 | 397 | 49% | +13.0% | -0.5% | 12% | 1% | 118 / 157 | 11.5 | 27 |
| G11.U100.G67 | month-end | Caution/Exit | drift | storm | +29.7% | -34.5% | 2026-11-20 | 1.19 | 479 | 49% | +18.5% | -0.2% | 13% | 1% | 153 / 193 | 17.0 | 27 |
| G11.U100.G67 | month-end | Caution/Exit | monthly EW | storm | +28.8% | -32.3% | 2026-11-20 | 1.20 | 479 | 49% | +18.5% | -0.2% | 13% | 1% | 153 / 193 | 17.0 | 27 |
| G11.U100.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.6% | -31.0% | 2026-11-20 | 1.17 | 485 | 48% | +16.0% | -0.4% | 13% | 1% | 123 / 176 | 15.7 | 27 |
| G11.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.3% | -29.7% | 2026-11-20 | 1.16 | 479 | 49% | +18.5% | -0.2% | 13% | 1% | 153 / 193 | 17.0 | 27 |
| G11.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.5% | -32.8% | 2019-03-06 | 1.05 | 479 | 49% | +18.5% | -0.2% | 13% | 1% | 153 / 193 | 17.0 | 27 |
| G11.U100.G67 | month-end | Caution/Exit | monthly EW | trend half | +25.7% | -36.1% | 2022-10-12 | 1.14 | 479 | 49% | +18.5% | -0.2% | 13% | 1% | 153 / 193 | 17.0 | 27 |
| G11.U100.G67 | month-end | Caution/Exit | monthly EW | none | +30.3% | -37.9% | 2022-10-12 | 1.16 | 479 | 49% | +18.5% | -0.2% | 13% | 1% | 153 / 193 | 17.0 | 27 |
| S&P 500 | | | | | +12.3% | -33.9% | 2020-03-23 | 0.78 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | G15.U100.G67 | G14.Q75.G67 | G14.U100.G67 | G13.Q75.G67 | G13.U100.G67 | G12.Q75.G67 | G12.U100.G67 | G11.Q75.G67 | G11.U100.G67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +19.6% | +13.7% | +21.7% | +9.5% | +22.6% | +9.1% | +25.6% | +15.6% | +22.4% | +15.6% | +13.4% |
| 2013 | +59.0% | +57.3% | +57.1% | +55.3% | +57.2% | +54.9% | +56.5% | +52.8% | +55.9% | +52.6% | +29.6% |
| 2014 | +16.8% | +19.9% | +15.9% | +19.7% | +14.7% | +15.8% | +15.9% | +17.6% | +17.5% | +19.0% | +11.4% |
| 2015 | +20.6% | +20.2% | +22.4% | +21.6% | +22.5% | +22.0% | +22.5% | +21.8% | +23.6% | +22.5% | -0.7% |
| 2016 | +11.7% | +12.2% | +12.7% | +11.3% | +12.2% | +10.3% | +13.1% | +11.5% | +9.0% | +11.5% | +9.5% |
| 2017 | +73.3% | +63.1% | +73.4% | +63.5% | +72.2% | +63.5% | +77.3% | +66.5% | +82.9% | +70.6% | +19.4% |
| 2018 | +16.3% | +16.7% | +18.0% | +19.1% | +18.4% | +19.4% | +19.3% | +19.8% | +20.7% | +22.0% | -6.2% |
| 2019 | +46.3% | +36.4% | +48.3% | +37.6% | +50.5% | +42.0% | +44.3% | +44.1% | +45.9% | +44.1% | +28.9% |
| 2020 | +109.3% | +78.4% | +113.5% | +85.9% | +112.4% | +84.9% | +129.8% | +88.4% | +127.0% | +99.8% | +16.3% |
| 2021 | +33.7% | +44.8% | +37.7% | +48.9% | +37.9% | +42.2% | +33.8% | +43.6% | +33.2% | +40.2% | +26.9% |
| 2022 | -14.4% | -14.1% | -14.7% | -14.3% | -14.8% | -14.9% | -14.1% | -15.0% | -14.1% | -14.3% | -19.4% |
| 2023 | +36.7% | +49.9% | +36.2% | +51.7% | +38.4% | +55.2% | +42.0% | +61.3% | +44.8% | +61.8% | +24.2% |
| 2024 | +33.4% | +45.0% | +31.4% | +43.8% | +29.6% | +39.0% | +28.2% | +39.3% | +31.2% | +41.3% | +23.3% |
| 2025 | +34.9% | +37.5% | +33.4% | +33.6% | +31.0% | +32.3% | +27.6% | +34.4% | +21.0% | +33.8% | +16.4% |
| 2026 | +18.4% | +7.6% | +21.6% | +12.2% | +23.0% | +14.0% | +21.3% | +15.6% | +9.6% | +10.6% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | G15.U100.G67 | G14.Q75.G67 | G14.U100.G67 | G13.Q75.G67 | G13.U100.G67 | G12.Q75.G67 | G12.U100.G67 | G11.Q75.G67 | G11.U100.G67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +16.2% | +11.5% | +18.7% | +7.8% | +18.1% | +9.8% | +17.4% | +12.2% | +12.9% | +8.8% | +13.4% |
| 2013 | +54.5% | +63.2% | +54.4% | +62.2% | +52.8% | +62.3% | +53.7% | +63.7% | +54.9% | +52.4% | +29.6% |
| 2014 | +20.6% | +21.5% | +21.5% | +20.9% | +19.6% | +19.7% | +17.9% | +17.7% | +18.0% | +17.0% | +11.4% |
| 2015 | +17.4% | +16.9% | +17.5% | +16.9% | +18.1% | +17.1% | +18.5% | +17.8% | +20.4% | +18.0% | -0.7% |
| 2016 | +13.5% | +7.2% | +11.2% | +7.2% | +14.5% | +7.2% | +16.0% | +7.3% | +15.8% | +11.1% | +9.5% |
| 2017 | +66.4% | +57.5% | +67.1% | +57.3% | +65.9% | +57.3% | +70.4% | +61.6% | +76.4% | +60.1% | +19.4% |
| 2018 | +10.3% | +12.6% | +12.1% | +14.4% | +14.5% | +15.7% | +13.9% | +16.3% | +16.3% | +18.4% | -6.2% |
| 2019 | +46.5% | +40.5% | +45.9% | +40.0% | +51.8% | +42.2% | +53.4% | +42.6% | +54.4% | +48.2% | +28.9% |
| 2020 | +105.7% | +74.0% | +105.6% | +80.2% | +104.8% | +82.3% | +117.1% | +82.3% | +119.2% | +84.2% | +16.3% |
| 2021 | +29.0% | +35.1% | +29.0% | +37.0% | +30.0% | +37.5% | +29.0% | +37.0% | +31.6% | +39.2% | +26.9% |
| 2022 | -15.1% | -14.3% | -15.4% | -14.6% | -15.7% | -14.8% | -15.9% | -14.9% | -16.3% | -15.5% | -19.4% |
| 2023 | +38.4% | +55.2% | +39.6% | +56.2% | +39.8% | +60.3% | +46.9% | +56.5% | +47.8% | +59.1% | +24.2% |
| 2024 | +48.6% | +51.1% | +49.6% | +53.6% | +50.3% | +54.0% | +47.1% | +47.6% | +49.1% | +47.4% | +23.3% |
| 2025 | +37.7% | +36.8% | +37.1% | +30.1% | +31.3% | +29.0% | +28.8% | +26.0% | +22.2% | +25.3% | +16.4% |
| 2026 | +2.8% | +9.1% | +4.5% | +0.1% | +4.9% | +1.9% | +1.9% | +1.4% | -3.4% | -2.5% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | G15.U100.G67 | G14.Q75.G67 | G14.U100.G67 | G13.Q75.G67 | G13.U100.G67 | G12.Q75.G67 | G12.U100.G67 | G11.Q75.G67 | G11.U100.G67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +21.9% | +14.1% | +23.7% | +9.8% | +25.0% | +9.5% | +28.1% | +15.9% | +24.7% | +15.9% | +13.4% |
| 2013 | +61.9% | +57.2% | +60.7% | +55.2% | +61.4% | +54.8% | +61.9% | +52.8% | +62.0% | +52.6% | +29.6% |
| 2014 | +22.3% | +26.0% | +22.6% | +26.8% | +22.1% | +24.0% | +24.1% | +25.9% | +26.0% | +27.3% | +11.4% |
| 2015 | +22.1% | +21.3% | +23.6% | +22.4% | +24.1% | +23.1% | +24.0% | +23.0% | +25.2% | +23.7% | -0.7% |
| 2016 | +9.2% | +9.5% | +10.2% | +8.6% | +9.9% | +7.9% | +10.8% | +9.0% | +6.9% | +9.0% | +9.5% |
| 2017 | +75.1% | +65.2% | +75.1% | +65.8% | +74.5% | +65.8% | +79.5% | +68.6% | +83.5% | +73.2% | +19.4% |
| 2018 | +16.4% | +16.1% | +18.4% | +19.5% | +18.9% | +20.1% | +20.0% | +20.5% | +21.5% | +22.5% | -6.2% |
| 2019 | +45.5% | +36.2% | +47.5% | +37.4% | +49.7% | +41.5% | +43.1% | +43.7% | +44.6% | +43.7% | +28.9% |
| 2020 | +114.6% | +82.8% | +118.8% | +90.0% | +118.2% | +88.6% | +134.9% | +92.5% | +132.5% | +104.4% | +16.3% |
| 2021 | +33.7% | +45.7% | +37.7% | +49.9% | +37.9% | +43.1% | +33.7% | +44.4% | +31.8% | +41.2% | +26.9% |
| 2022 | -14.7% | -14.3% | -14.8% | -14.4% | -15.0% | -15.0% | -14.3% | -15.1% | -14.2% | -14.3% | -19.4% |
| 2023 | +35.3% | +48.3% | +34.9% | +50.1% | +37.1% | +53.7% | +40.3% | +60.2% | +42.6% | +60.6% | +24.2% |
| 2024 | +31.9% | +41.9% | +30.0% | +40.6% | +28.0% | +36.7% | +26.9% | +37.1% | +29.7% | +38.8% | +23.3% |
| 2025 | +33.8% | +36.9% | +32.0% | +32.9% | +29.5% | +31.7% | +25.7% | +33.6% | +18.0% | +32.5% | +16.4% |
| 2026 | +27.9% | +6.6% | +31.9% | +10.7% | +30.5% | +12.6% | +28.9% | +14.1% | +9.2% | +8.4% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +51.7% | +139.9% | +35.5% | +68.8% |  | +74.0% |
| G15.Q75.G67 | daily | monthly EW | storm | +53.3% | +137.6% | +37.6% | +63.7% |  | +73.0% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +52.7% | +156.0% | +36.8% | +72.8% |  | +79.6% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +54.4% | +150.1% | +36.5% | +67.5% |  | +77.1% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +56.4% | +154.0% | +36.4% | +90.5% |  | +84.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +57.2% | +149.5% | +37.9% | +84.8% |  | +82.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +53.5% | +149.2% | +38.5% | +80.9% |  | +80.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +65.2% | +146.0% | +35.9% | +75.2% |  | +80.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +64.5% | +149.0% | +35.9% | +74.5% |  | +81.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +59.4% | +115.9% | +40.5% | +77.0% |  | +73.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +59.6% | +131.8% | +41.6% | +82.1% |  | +78.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +59.5% | +147.2% | +42.5% | +92.1% |  | +85.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +58.4% | +139.9% | +41.9% | +85.1% |  | +81.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +58.2% | +144.2% | +38.5% | +89.5% |  | +82.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +38.1% | +106.8% | +33.7% | +68.3% |  | +61.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +20.9% | +70.7% | +29.6% | +52.1% |  | +43.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +42.5% | +116.6% | +34.2% | +74.1% |  | +66.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +66.9% | +172.8% | +45.5% | +97.6% |  | +95.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +27.0% | +90.0% | +28.7% | +56.8% |  | +50.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +34.1% | +108.5% | +37.4% | +53.2% |  | +58.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +27.0% | +82.1% | +28.3% | +56.8% |  | +48.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +27.9% | +115.2% | +28.2% | +49.6% |  | +55.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +94.6% | +269.3% | +47.2% | +138.6% |  | +137.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +67.9% | +160.8% | +29.0% | +98.8% |  | +89.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +69.7% | +154.5% | +30.5% | +85.2% |  | +85.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +59.9% | +119.1% | +37.9% | +74.3% |  | +72.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +68.7% | +131.6% | +37.9% | +78.6% |  | +79.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +89.8% | +164.8% | +37.9% | +102.3% |  | +98.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +78.4% | +144.6% | +37.9% | +82.8% |  | +85.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +100.3% | +179.0% | +37.9% | +106.9% |  | +106.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +92.9% | +177.0% | +37.9% | +110.9% |  | +104.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +71.4% | +140.9% | +37.9% | +72.0% |  | +80.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +98.6% | +195.2% | +37.9% | +89.6% |  | +105.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +101.0% | +207.5% | +37.9% | +89.4% |  | +109.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +101.4% | +212.0% | +37.9% | +97.1% |  | +112.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +57.2% | +149.5% | +33.8% | +84.8% |  | +81.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +94.6% | +269.3% | +33.8% | +138.6% |  | +134.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +94.6% | +269.3% | +37.9% | +138.6% |  | +135.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +57.2% | +149.5% | +47.2% | +84.8% |  | +84.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +57.2% | +149.5% | +80.6% | +84.8% |  | +93.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +57.2% | +149.5% | +37.3% | +84.8% |  | +82.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +57.2% | +149.5% | +47.2% | +84.8% |  | +84.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +57.2% | +149.5% | +76.0% | +84.8% |  | +91.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +57.2% | +149.5% | +57.5% | +84.8% |  | +87.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +94.6% | +269.3% | +57.5% | +138.6% |  | +140.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +94.6% | +269.3% | +93.3% | +138.6% |  | +148.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +94.6% | +269.3% | +41.1% | +138.6% |  | +135.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +94.6% | +269.3% | +57.5% | +138.6% |  | +140.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +94.6% | +269.3% | +88.4% | +138.6% |  | +147.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +56.9% | +174.1% | +53.4% | +108.5% |  | +98.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +59.7% | +217.6% | +75.2% | +136.1% |  | +122.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +71.0% | +247.8% | +82.3% | +138.6% |  | +134.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +82.4% | +264.0% | +86.1% | +138.6% |  | +142.8% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +51.0% | +151.6% | +37.9% | +97.1% |  | +84.4% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +51.3% | +148.3% | +40.2% | +89.7% |  | +82.4% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +60.7% | +172.4% | +47.5% | +102.4% |  | +95.8% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +84.5% | +264.3% | +74.4% | +149.5% |  | +143.2% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +43.5% | +142.7% | +28.6% | +73.0% |  | +71.9% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +44.6% | +137.5% | +28.9% | +66.8% |  | +69.5% |
| G15.Q75.G67 | month-end | drift | storm | +55.4% | +155.9% | +37.7% | +94.0% |  | +85.8% |
| G15.Q75.G67 | month-end | monthly EW | storm | +55.5% | +146.9% | +39.4% | +86.2% |  | +82.0% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +34.8% | +106.5% | +35.2% | +69.6% |  | +61.5% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +16.4% | +71.9% | +31.0% | +53.8% |  | +43.3% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +38.4% | +120.6% | +40.0% | +75.3% |  | +68.6% |
| G15.Q75.G67 | month-end | monthly EW | none | +63.6% | +180.8% | +48.6% | +98.6% |  | +97.9% |
| G15.U100.G67 | daily | drift | storm | +58.4% | +112.0% | +44.5% | +74.2% |  | +72.3% |
| G15.U100.G67 | daily | monthly EW | storm | +57.8% | +106.7% | +45.2% | +72.7% |  | +70.6% |
| G15.U100.G67 | daily, 3-day confirmation | drift | storm | +48.0% | +113.9% | +50.1% | +71.5% |  | +70.9% |
| G15.U100.G67 | daily, 3-day confirmation | monthly EW | storm | +47.4% | +108.0% | +49.2% | +70.4% |  | +68.8% |
| G15.U100.G67 | daily, 5-day confirmation | drift | storm | +46.7% | +119.3% | +49.9% | +81.2% |  | +74.3% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | storm | +46.6% | +114.9% | +51.5% | +80.5% |  | +73.4% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +44.7% | +112.7% | +51.7% | +78.2% |  | +71.8% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +29.1% | +86.2% | +44.9% | +62.1% |  | +55.6% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +13.2% | +60.7% | +38.4% | +44.8% |  | +39.3% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | trend half | +33.1% | +97.1% | +48.1% | +68.5% |  | +61.7% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | none | +55.4% | +139.7% | +61.1% | +94.7% |  | +87.8% |
| G15.U100.G67 | daily, 5-day confirmation, list join | drift | storm | +47.7% | +112.5% | +50.4% | +97.4% |  | +77.0% |
| G15.U100.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +46.2% | +107.9% | +52.5% | +93.9% |  | +75.1% |
| G15.U100.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +62.2% | +104.7% | +36.9% | +91.8% |  | +73.9% |
| G15.U100.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +59.9% | +100.5% | +37.8% | +85.3% |  | +70.9% |
| G15.U100.G67 | month-end | drift | storm | +50.3% | +115.0% | +55.2% | +94.6% |  | +78.8% |
| G15.U100.G67 | month-end | monthly EW | storm | +48.9% | +106.4% | +56.6% | +88.1% |  | +75.0% |
| G15.U100.G67 | month-end | monthly EW | storm + trend half | +30.3% | +80.8% | +49.5% | +69.2% |  | +57.4% |
| G15.U100.G67 | month-end | monthly EW | storm + trend out | +13.5% | +57.9% | +42.5% | +51.6% |  | +41.4% |
| G15.U100.G67 | month-end | monthly EW | trend half | +33.7% | +92.5% | +57.2% | +75.2% |  | +64.7% |
| G15.U100.G67 | month-end | monthly EW | none | +56.5% | +132.9% | +67.6% | +101.5% |  | +89.6% |
| G14.Q75.G67 | daily | drift | storm | +52.5% | +140.2% | +35.8% | +73.5% |  | +75.5% |
| G14.Q75.G67 | daily | monthly EW | storm | +54.0% | +137.7% | +37.8% | +68.0% |  | +74.4% |
| G14.Q75.G67 | daily, 3-day confirmation | drift | storm | +56.3% | +164.9% | +36.5% | +75.1% |  | +83.2% |
| G14.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +58.1% | +159.6% | +35.9% | +70.7% |  | +81.1% |
| G14.Q75.G67 | daily, 5-day confirmation | drift | storm | +59.3% | +158.9% | +36.0% | +90.4% |  | +86.2% |
| G14.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +60.1% | +154.2% | +37.3% | +84.1% |  | +83.9% |
| G14.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +56.0% | +153.8% | +38.2% | +78.9% |  | +81.7% |
| G14.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +40.4% | +110.6% | +33.2% | +66.1% |  | +62.6% |
| G14.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +22.6% | +73.9% | +29.1% | +48.8% |  | +43.6% |
| G14.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +45.2% | +120.6% | +33.7% | +71.4% |  | +67.7% |
| G14.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +70.7% | +177.9% | +45.0% | +95.5% |  | +97.3% |
| G14.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +52.8% | +151.5% | +38.2% | +100.5% |  | +85.8% |
| G14.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +53.2% | +147.6% | +40.5% | +92.7% |  | +83.5% |
| G14.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +47.3% | +152.4% | +27.9% | +64.3% |  | +73.0% |
| G14.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +49.2% | +148.7% | +28.0% | +59.4% |  | +71.3% |
| G14.Q75.G67 | month-end | drift | storm | +55.2% | +153.8% | +39.1% | +97.7% |  | +86.4% |
| G14.Q75.G67 | month-end | monthly EW | storm | +55.1% | +143.5% | +40.7% | +90.0% |  | +82.3% |
| G14.Q75.G67 | month-end | monthly EW | storm + trend half | +34.3% | +103.6% | +36.4% | +73.1% |  | +61.9% |
| G14.Q75.G67 | month-end | monthly EW | storm + trend out | +15.9% | +69.6% | +32.0% | +56.9% |  | +43.6% |
| G14.Q75.G67 | month-end | monthly EW | trend half | +38.1% | +117.6% | +41.2% | +78.9% |  | +68.9% |
| G14.Q75.G67 | month-end | monthly EW | none | +63.5% | +176.9% | +49.9% | +102.7% |  | +98.3% |
| G14.U100.G67 | daily | drift | storm | +58.6% | +113.5% | +46.2% | +64.3% |  | +70.6% |
| G14.U100.G67 | daily | monthly EW | storm | +58.0% | +108.0% | +46.6% | +61.5% |  | +68.5% |
| G14.U100.G67 | daily, 3-day confirmation | drift | storm | +47.9% | +123.4% | +51.3% | +67.0% |  | +72.4% |
| G14.U100.G67 | daily, 3-day confirmation | monthly EW | storm | +47.4% | +117.5% | +49.8% | +64.2% |  | +69.7% |
| G14.U100.G67 | daily, 5-day confirmation | drift | storm | +48.1% | +126.9% | +51.8% | +78.1% |  | +76.2% |
| G14.U100.G67 | daily, 5-day confirmation | monthly EW | storm | +48.1% | +123.0% | +53.2% | +76.8% |  | +75.3% |
| G14.U100.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +46.7% | +122.7% | +53.7% | +74.1% |  | +74.3% |
| G14.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +30.5% | +90.2% | +46.5% | +59.4% |  | +56.6% |
| G14.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +14.4% | +61.5% | +39.8% | +42.8% |  | +39.6% |
| G14.U100.G67 | daily, 5-day confirmation | monthly EW | trend half | +34.5% | +101.1% | +49.7% | +65.2% |  | +62.6% |
| G14.U100.G67 | daily, 5-day confirmation | monthly EW | none | +57.0% | +148.4% | +63.0% | +89.8% |  | +89.5% |
| G14.U100.G67 | daily, 5-day confirmation, list join | drift | storm | +48.0% | +121.8% | +52.2% | +89.0% |  | +77.8% |
| G14.U100.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +46.8% | +117.8% | +54.1% | +84.5% |  | +75.8% |
| G14.U100.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +63.5% | +106.2% | +37.1% | +79.8% |  | +71.6% |
| G14.U100.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +61.2% | +101.8% | +37.5% | +72.4% |  | +68.2% |
| G14.U100.G67 | month-end | drift | storm | +50.3% | +125.3% | +56.2% | +85.4% |  | +79.3% |
| G14.U100.G67 | month-end | monthly EW | storm | +48.7% | +116.1% | +57.7% | +78.3% |  | +75.2% |
| G14.U100.G67 | month-end | monthly EW | storm + trend half | +29.9% | +87.6% | +50.8% | +62.4% |  | +57.7% |
| G14.U100.G67 | month-end | monthly EW | storm + trend out | +13.1% | +62.2% | +44.0% | +47.3% |  | +41.6% |
| G14.U100.G67 | month-end | monthly EW | trend half | +33.5% | +98.8% | +58.6% | +67.7% |  | +64.7% |
| G14.U100.G67 | month-end | monthly EW | none | +56.6% | +141.9% | +68.8% | +89.9% |  | +89.3% |
| G13.Q75.G67 | daily | drift | storm | +54.6% | +133.9% | +33.7% | +67.7% |  | +72.5% |
| G13.Q75.G67 | daily | monthly EW | storm | +56.6% | +130.6% | +34.9% | +63.9% |  | +71.5% |
| G13.Q75.G67 | daily, 3-day confirmation | drift | storm | +58.7% | +165.7% | +38.0% | +72.7% |  | +83.8% |
| G13.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +60.6% | +160.3% | +37.2% | +68.7% |  | +81.7% |
| G13.Q75.G67 | daily, 5-day confirmation | drift | storm | +61.7% | +159.0% | +38.4% | +84.1% |  | +85.8% |
| G13.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +62.6% | +153.8% | +39.7% | +79.7% |  | +83.9% |
| G13.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +58.4% | +152.6% | +40.4% | +75.2% |  | +81.6% |
| G13.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +42.5% | +110.2% | +35.3% | +62.2% |  | +62.5% |
| G13.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +24.4% | +73.4% | +30.9% | +45.3% |  | +43.5% |
| G13.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +47.4% | +120.2% | +35.8% | +67.3% |  | +67.6% |
| G13.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +73.3% | +177.5% | +47.4% | +90.8% |  | +97.3% |
| G13.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +58.5% | +152.1% | +38.5% | +88.1% |  | +84.3% |
| G13.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +59.3% | +147.6% | +40.3% | +84.8% |  | +83.0% |
| G13.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +50.5% | +149.0% | +28.1% | +53.0% |  | +70.1% |
| G13.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +52.8% | +144.6% | +27.5% | +52.7% |  | +69.4% |
| G13.Q75.G67 | month-end | drift | storm | +60.9% | +156.1% | +39.6% | +88.6% |  | +86.3% |
| G13.Q75.G67 | month-end | monthly EW | storm | +61.2% | +145.2% | +41.0% | +83.3% |  | +82.7% |
| G13.Q75.G67 | month-end | monthly EW | storm + trend half | +39.6% | +104.9% | +37.4% | +67.0% |  | +62.2% |
| G13.Q75.G67 | month-end | monthly EW | storm + trend out | +20.3% | +70.5% | +33.7% | +51.4% |  | +44.0% |
| G13.Q75.G67 | month-end | monthly EW | trend half | +43.5% | +118.7% | +42.2% | +72.6% |  | +69.3% |
| G13.Q75.G67 | month-end | monthly EW | none | +70.0% | +178.2% | +50.2% | +95.6% |  | +98.5% |
| G13.U100.G67 | daily | drift | storm | +61.7% | +123.4% | +46.8% | +63.0% |  | +73.7% |
| G13.U100.G67 | daily | monthly EW | storm | +61.3% | +117.7% | +47.0% | +61.9% |  | +72.0% |
| G13.U100.G67 | daily, 3-day confirmation | drift | storm | +53.1% | +131.6% | +52.7% | +65.3% |  | +75.7% |
| G13.U100.G67 | daily, 3-day confirmation | monthly EW | storm | +53.1% | +127.4% | +51.0% | +62.0% |  | +73.4% |
| G13.U100.G67 | daily, 5-day confirmation | drift | storm | +53.0% | +129.8% | +55.5% | +75.0% |  | +78.3% |
| G13.U100.G67 | daily, 5-day confirmation | monthly EW | storm | +53.3% | +126.4% | +56.9% | +73.9% |  | +77.6% |
| G13.U100.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +51.5% | +126.1% | +57.0% | +70.1% |  | +76.2% |
| G13.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +34.8% | +92.9% | +49.4% | +56.6% |  | +58.4% |
| G13.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +18.0% | +63.7% | +42.1% | +40.2% |  | +41.0% |
| G13.U100.G67 | daily, 5-day confirmation | monthly EW | trend half | +39.2% | +103.4% | +52.7% | +62.1% |  | +64.4% |
| G13.U100.G67 | daily, 5-day confirmation | monthly EW | none | +63.0% | +150.6% | +66.9% | +86.1% |  | +91.6% |
| G13.U100.G67 | daily, 5-day confirmation, list join | drift | storm | +52.3% | +124.8% | +53.9% | +84.2% |  | +78.8% |
| G13.U100.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +51.5% | +120.5% | +55.9% | +82.7% |  | +77.6% |
| G13.U100.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +65.9% | +115.7% | +36.4% | +70.3% |  | +72.1% |
| G13.U100.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +64.5% | +111.4% | +37.2% | +66.4% |  | +69.9% |
| G13.U100.G67 | month-end | drift | storm | +52.6% | +129.6% | +60.6% | +80.8% |  | +80.9% |
| G13.U100.G67 | month-end | monthly EW | storm | +51.0% | +119.6% | +61.9% | +75.6% |  | +77.0% |
| G13.U100.G67 | month-end | monthly EW | storm + trend half | +32.2% | +90.4% | +54.7% | +60.5% |  | +59.4% |
| G13.U100.G67 | month-end | monthly EW | storm + trend out | +15.2% | +64.5% | +47.7% | +45.9% |  | +43.3% |
| G13.U100.G67 | month-end | monthly EW | trend half | +35.8% | +101.5% | +62.4% | +65.7% |  | +66.4% |
| G13.U100.G67 | month-end | monthly EW | none | +59.0% | +145.1% | +72.1% | +87.0% |  | +90.8% |
| G12.Q75.G67 | daily | drift | storm | +54.1% | +146.4% | +43.3% | +68.2% |  | +78.0% |
| G12.Q75.G67 | daily | monthly EW | storm | +55.9% | +143.7% | +44.1% | +64.1% |  | +77.0% |
| G12.Q75.G67 | daily, 3-day confirmation | drift | storm | +54.1% | +184.9% | +41.1% | +68.8% |  | +87.2% |
| G12.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +56.3% | +179.9% | +40.6% | +64.8% |  | +85.4% |
| G12.Q75.G67 | daily, 5-day confirmation | drift | storm | +54.2% | +179.9% | +41.6% | +81.3% |  | +89.3% |
| G12.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +55.5% | +175.5% | +43.4% | +77.4% |  | +87.9% |
| G12.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +51.6% | +174.8% | +42.0% | +73.1% |  | +85.4% |
| G12.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +36.4% | +125.8% | +38.8% | +60.1% |  | +65.3% |
| G12.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +19.1% | +84.3% | +34.2% | +43.4% |  | +45.2% |
| G12.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +41.0% | +136.6% | +36.5% | +65.1% |  | +69.8% |
| G12.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +65.8% | +201.3% | +47.7% | +88.3% |  | +100.8% |
| G12.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +56.4% | +166.7% | +48.3% | +85.1% |  | +89.1% |
| G12.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +57.1% | +162.6% | +50.3% | +81.0% |  | +87.8% |
| G12.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +45.7% | +166.0% | +32.0% | +54.3% |  | +74.5% |
| G12.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +47.7% | +162.1% | +31.9% | +54.3% |  | +74.0% |
| G12.Q75.G67 | month-end | drift | storm | +63.5% | +171.5% | +46.7% | +86.2% |  | +92.0% |
| G12.Q75.G67 | month-end | monthly EW | storm | +63.8% | +161.1% | +48.1% | +79.6% |  | +88.2% |
| G12.Q75.G67 | month-end | monthly EW | storm + trend half | +41.7% | +115.7% | +44.8% | +64.3% |  | +66.6% |
| G12.Q75.G67 | month-end | monthly EW | storm + trend out | +22.1% | +77.4% | +41.4% | +49.5% |  | +47.6% |
| G12.Q75.G67 | month-end | monthly EW | trend half | +45.7% | +130.6% | +48.6% | +69.8% |  | +73.7% |
| G12.Q75.G67 | month-end | monthly EW | none | +72.7% | +197.2% | +54.7% | +91.6% |  | +104.1% |
| G12.U100.G67 | daily | drift | storm | +65.2% | +120.4% | +55.3% | +65.9% |  | +76.7% |
| G12.U100.G67 | daily | monthly EW | storm | +64.9% | +114.4% | +55.5% | +64.9% |  | +74.9% |
| G12.U100.G67 | daily, 3-day confirmation | drift | storm | +57.1% | +133.1% | +61.1% | +68.9% |  | +80.1% |
| G12.U100.G67 | daily, 3-day confirmation | monthly EW | storm | +57.0% | +128.9% | +60.4% | +65.5% |  | +77.9% |
| G12.U100.G67 | daily, 5-day confirmation | drift | storm | +55.3% | +131.2% | +62.2% | +77.1% |  | +81.4% |
| G12.U100.G67 | daily, 5-day confirmation | monthly EW | storm | +55.6% | +127.5% | +63.2% | +75.9% |  | +80.5% |
| G12.U100.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +52.5% | +126.8% | +58.6% | +72.1% |  | +77.5% |
| G12.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +36.8% | +94.1% | +56.6% | +58.4% |  | +61.5% |
| G12.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +19.8% | +64.9% | +50.1% | +41.8% |  | +44.1% |
| G12.U100.G67 | daily, 5-day confirmation | monthly EW | trend half | +41.3% | +104.6% | +56.5% | +64.0% |  | +66.6% |
| G12.U100.G67 | daily, 5-day confirmation | monthly EW | none | +65.4% | +151.8% | +67.7% | +88.2% |  | +93.3% |
| G12.U100.G67 | daily, 5-day confirmation, list join | drift | storm | +55.0% | +120.5% | +61.1% | +84.6% |  | +80.3% |
| G12.U100.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +54.2% | +116.0% | +62.8% | +82.9% |  | +79.0% |
| G12.U100.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +67.6% | +131.2% | +42.1% | +76.0% |  | +79.2% |
| G12.U100.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +66.3% | +126.4% | +43.7% | +72.0% |  | +77.1% |
| G12.U100.G67 | month-end | drift | storm | +53.0% | +125.7% | +55.1% | +75.7% |  | +77.4% |
| G12.U100.G67 | month-end | monthly EW | storm | +51.3% | +115.2% | +58.3% | +71.1% |  | +74.0% |
| G12.U100.G67 | month-end | monthly EW | storm + trend half | +32.4% | +86.8% | +52.6% | +56.1% |  | +57.0% |
| G12.U100.G67 | month-end | monthly EW | storm + trend out | +15.5% | +61.5% | +47.0% | +41.8% |  | +41.4% |
| G12.U100.G67 | month-end | monthly EW | trend half | +36.1% | +97.5% | +61.1% | +61.2% |  | +64.0% |
| G12.U100.G67 | month-end | monthly EW | none | +59.3% | +139.5% | +68.0% | +82.2% |  | +87.2% |
| G11.Q75.G67 | daily | drift | storm | +52.9% | +159.7% | +44.7% | +45.8% |  | +75.8% |
| G11.Q75.G67 | daily | monthly EW | storm | +54.7% | +157.2% | +46.2% | +44.8% |  | +75.7% |
| G11.Q75.G67 | daily, 3-day confirmation | drift | storm | +56.0% | +183.8% | +43.1% | +43.4% |  | +81.6% |
| G11.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +58.2% | +177.7% | +43.1% | +42.9% |  | +80.5% |
| G11.Q75.G67 | daily, 5-day confirmation | drift | storm | +55.3% | +174.1% | +43.9% | +62.2% |  | +83.9% |
| G11.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +56.7% | +169.3% | +46.2% | +60.0% |  | +83.0% |
| G11.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +52.9% | +170.7% | +45.1% | +57.9% |  | +81.6% |
| G11.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +37.4% | +127.0% | +41.8% | +43.3% |  | +62.4% |
| G11.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +19.9% | +90.7% | +37.4% | +27.6% |  | +43.9% |
| G11.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +42.0% | +141.8% | +38.1% | +47.6% |  | +67.4% |
| G11.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +67.0% | +204.5% | +48.5% | +69.5% |  | +97.4% |
| G11.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +55.7% | +159.3% | +49.5% | +67.1% |  | +82.9% |
| G11.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +56.6% | +153.9% | +52.2% | +64.9% |  | +81.9% |
| G11.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +49.0% | +163.6% | +31.1% | +42.9% |  | +71.6% |
| G11.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +51.7% | +159.8% | +31.0% | +42.5% |  | +71.2% |
| G11.Q75.G67 | month-end | drift | storm | +63.3% | +174.5% | +47.1% | +68.2% |  | +88.3% |
| G11.Q75.G67 | month-end | monthly EW | storm | +64.3% | +163.2% | +48.9% | +64.0% |  | +85.1% |
| G11.Q75.G67 | month-end | monthly EW | storm + trend half | +42.0% | +118.5% | +45.6% | +49.3% |  | +63.8% |
| G11.Q75.G67 | month-end | monthly EW | storm + trend out | +22.1% | +80.6% | +42.2% | +35.1% |  | +45.0% |
| G11.Q75.G67 | month-end | monthly EW | trend half | +45.9% | +133.6% | +49.5% | +54.3% |  | +70.8% |
| G11.Q75.G67 | month-end | monthly EW | none | +73.2% | +199.6% | +55.6% | +75.0% |  | +100.9% |
| G11.U100.G67 | daily | drift | storm | +66.1% | +129.5% | +57.2% | +56.2% |  | +77.3% |
| G11.U100.G67 | daily | monthly EW | storm | +65.8% | +123.7% | +57.4% | +56.6% |  | +75.9% |
| G11.U100.G67 | daily, 3-day confirmation | drift | storm | +57.1% | +144.4% | +61.5% | +57.6% |  | +80.1% |
| G11.U100.G67 | daily, 3-day confirmation | monthly EW | storm | +57.0% | +139.6% | +60.8% | +55.9% |  | +78.3% |
| G11.U100.G67 | daily, 5-day confirmation | drift | storm | +55.3% | +143.6% | +62.6% | +69.5% |  | +82.8% |
| G11.U100.G67 | daily, 5-day confirmation | monthly EW | storm | +55.6% | +139.3% | +63.8% | +69.0% |  | +81.9% |
| G11.U100.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +52.5% | +138.1% | +58.9% | +66.6% |  | +79.0% |
| G11.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +36.8% | +103.0% | +57.1% | +51.8% |  | +62.2% |
| G11.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +19.8% | +71.3% | +50.4% | +35.6% |  | +44.3% |
| G11.U100.G67 | daily, 5-day confirmation | monthly EW | trend half | +41.3% | +113.9% | +57.0% | +57.1% |  | +67.3% |
| G11.U100.G67 | daily, 5-day confirmation | monthly EW | none | +65.4% | +164.9% | +68.2% | +80.8% |  | +94.9% |
| G11.U100.G67 | daily, 5-day confirmation, list join | drift | storm | +58.0% | +126.5% | +63.0% | +76.9% |  | +81.1% |
| G11.U100.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +57.2% | +121.0% | +64.9% | +75.9% |  | +79.7% |
| G11.U100.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +67.6% | +136.8% | +41.0% | +62.0% |  | +76.8% |
| G11.U100.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +66.3% | +131.2% | +42.6% | +59.3% |  | +74.9% |
| G11.U100.G67 | month-end | drift | storm | +59.3% | +132.3% | +57.3% | +68.6% |  | +79.4% |
| G11.U100.G67 | month-end | monthly EW | storm | +58.1% | +120.2% | +60.9% | +64.1% |  | +75.8% |
| G11.U100.G67 | month-end | monthly EW | storm + trend half | +38.3% | +90.1% | +55.1% | +49.8% |  | +58.3% |
| G11.U100.G67 | month-end | monthly EW | storm + trend out | +20.4% | +63.5% | +49.3% | +36.0% |  | +42.3% |
| G11.U100.G67 | month-end | monthly EW | trend half | +42.1% | +101.2% | +63.7% | +54.6% |  | +65.4% |
| G11.U100.G67 | month-end | monthly EW | none | +66.5% | +145.6% | +70.8% | +74.8% |  | +89.4% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm [executed one close later] | -25.8% | -21.7% | -22.0% | -28.2% | -26.1% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -25.0% | -22.6% | -20.5% | -26.4% | -24.2% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -25.4% | -22.6% | -20.6% | -26.4% | -24.2% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -23.3% | -22.5% | -24.2% | -27.0% | -29.4% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -24.8% | -22.8% | -25.2% | -26.3% | -31.2% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -26.4% | -23.0% | -24.8% | -27.1% | -31.6% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -27.5% | -23.0% | -24.0% | -27.0% | -27.5% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -25.8% | -22.9% | -23.0% | -27.2% | -27.5% |
| G15.Q75.G67 | storm + trend half | -26.4% | -18.8% | -21.3% | -23.4% | -24.2% |
| G15.Q75.G67 | storm + trend out | -28.6% | -14.5% | -21.3% | -20.0% | -22.6% |
| G15.Q75.G67 | trend half | -28.3% | -24.6% | -29.3% | -23.8% | -24.2% |
| G15.Q75.G67 | none | -28.9% | -34.1% | -32.3% | -27.6% | -26.8% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -19.4% | -14.8% | -20.2% | -19.7% | -19.2% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -20.2% | -17.0% | -21.3% | -22.4% | -24.6% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -19.4% | -14.8% | -25.6% | -19.7% | -19.2% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -22.6% | -20.9% | -18.6% | -20.4% | -13.9% |
| G15.Q75.G67 | storm, V-shape 2x all | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm + V 1x all | -24.9% | -22.2% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm + V 2x top-quartile | -24.9% | -22.2% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm + V 2x all | -24.9% | -22.2% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm + V 3x top-quartile | -24.9% | -22.2% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -24.9% | -22.2% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm + V stop-sized all | -24.9% | -22.2% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm + V 2x all, index exit | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm, 2x in V windows | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | -24.9% | -23.0% | -21.3% | -26.9% | -26.8% |
| G15.U100.G67 | storm | -24.5% | -21.1% | -20.9% | -25.5% | -27.0% |
| G15.U100.G67 | storm [executed one close later] | -25.2% | -20.0% | -21.3% | -26.8% | -26.7% |
| G15.U100.G67 | storm + trend half | -26.4% | -18.0% | -20.9% | -22.3% | -24.6% |
| G15.U100.G67 | storm + trend out | -29.0% | -14.9% | -20.9% | -19.0% | -22.8% |
| G15.U100.G67 | trend half | -28.2% | -22.6% | -30.8% | -22.9% | -24.6% |
| G15.U100.G67 | none | -28.1% | -30.3% | -36.0% | -26.8% | -27.0% |
| G14.Q75.G67 | storm | -25.7% | -22.3% | -21.5% | -26.4% | -26.8% |
| G14.Q75.G67 | storm [executed one close later] | -27.2% | -20.9% | -22.2% | -27.8% | -26.1% |
| G14.Q75.G67 | storm + trend half | -27.7% | -18.0% | -21.5% | -23.6% | -24.2% |
| G14.Q75.G67 | storm + trend out | -30.4% | -13.7% | -21.5% | -20.8% | -22.6% |
| G14.Q75.G67 | trend half | -28.9% | -24.0% | -27.6% | -24.0% | -24.2% |
| G14.Q75.G67 | none | -28.2% | -33.8% | -29.0% | -27.2% | -26.8% |
| G14.U100.G67 | storm | -23.2% | -21.0% | -20.8% | -25.4% | -27.0% |
| G14.U100.G67 | storm [executed one close later] | -24.2% | -19.9% | -21.2% | -26.7% | -26.7% |
| G14.U100.G67 | storm + trend half | -26.0% | -17.7% | -20.8% | -22.2% | -24.6% |
| G14.U100.G67 | storm + trend out | -29.4% | -14.4% | -20.8% | -19.1% | -22.8% |
| G14.U100.G67 | trend half | -27.7% | -22.0% | -30.8% | -22.8% | -24.6% |
| G14.U100.G67 | none | -26.9% | -29.4% | -36.0% | -26.6% | -27.0% |
| G13.Q75.G67 | storm | -25.7% | -22.3% | -22.5% | -26.4% | -24.9% |
| G13.Q75.G67 | storm [executed one close later] | -27.2% | -20.9% | -23.4% | -27.8% | -23.5% |
| G13.Q75.G67 | storm + trend half | -27.7% | -18.0% | -22.5% | -23.6% | -22.6% |
| G13.Q75.G67 | storm + trend out | -30.4% | -13.7% | -22.5% | -20.8% | -21.3% |
| G13.Q75.G67 | trend half | -28.9% | -24.0% | -27.4% | -24.0% | -22.6% |
| G13.Q75.G67 | none | -28.2% | -33.8% | -28.3% | -27.2% | -24.9% |
| G13.U100.G67 | storm | -24.0% | -21.4% | -22.7% | -25.1% | -25.7% |
| G13.U100.G67 | storm [executed one close later] | -25.3% | -20.4% | -23.3% | -26.9% | -25.1% |
| G13.U100.G67 | storm + trend half | -27.2% | -17.9% | -22.7% | -22.2% | -22.9% |
| G13.U100.G67 | storm + trend out | -31.1% | -14.5% | -22.7% | -19.4% | -22.1% |
| G13.U100.G67 | trend half | -28.4% | -22.6% | -28.9% | -22.8% | -22.9% |
| G13.U100.G67 | none | -26.7% | -30.4% | -31.5% | -26.3% | -25.7% |
| G12.Q75.G67 | storm | -25.7% | -22.2% | -22.4% | -26.7% | -24.9% |
| G12.Q75.G67 | storm [executed one close later] | -27.3% | -20.7% | -23.8% | -27.9% | -23.3% |
| G12.Q75.G67 | storm + trend half | -27.7% | -17.9% | -22.4% | -23.7% | -22.3% |
| G12.Q75.G67 | storm + trend out | -30.5% | -13.5% | -22.4% | -20.9% | -22.3% |
| G12.Q75.G67 | trend half | -29.0% | -24.6% | -32.4% | -24.1% | -22.3% |
| G12.Q75.G67 | none | -28.2% | -35.0% | -35.0% | -27.4% | -24.9% |
| G12.U100.G67 | storm | -24.0% | -20.5% | -23.3% | -25.5% | -26.2% |
| G12.U100.G67 | storm [executed one close later] | -25.3% | -19.3% | -24.2% | -27.2% | -25.7% |
| G12.U100.G67 | storm + trend half | -27.2% | -17.0% | -23.3% | -22.5% | -23.3% |
| G12.U100.G67 | storm + trend out | -31.1% | -13.5% | -23.3% | -19.5% | -21.5% |
| G12.U100.G67 | trend half | -28.4% | -21.6% | -36.6% | -23.1% | -23.3% |
| G12.U100.G67 | none | -26.7% | -29.5% | -44.0% | -26.7% | -26.2% |
| G11.Q75.G67 | storm | -25.7% | -22.5% | -22.4% | -26.4% | -25.9% |
| G11.Q75.G67 | storm [executed one close later] | -27.3% | -20.9% | -23.8% | -27.4% | -24.2% |
| G11.Q75.G67 | storm + trend half | -27.7% | -18.2% | -22.4% | -23.7% | -23.9% |
| G11.Q75.G67 | storm + trend out | -30.5% | -14.0% | -22.4% | -21.2% | -23.9% |
| G11.Q75.G67 | trend half | -29.0% | -25.0% | -32.4% | -24.0% | -23.9% |
| G11.Q75.G67 | none | -28.2% | -35.3% | -35.0% | -27.0% | -25.9% |
| G11.U100.G67 | storm | -23.9% | -20.0% | -22.7% | -25.1% | -26.4% |
| G11.U100.G67 | storm [executed one close later] | -25.2% | -18.8% | -23.7% | -26.8% | -25.5% |
| G11.U100.G67 | storm + trend half | -27.1% | -16.5% | -22.7% | -22.1% | -24.3% |
| G11.U100.G67 | storm + trend out | -31.1% | -13.1% | -22.7% | -19.3% | -24.3% |
| G11.U100.G67 | trend half | -28.4% | -21.4% | -35.8% | -22.7% | -24.3% |
| G11.U100.G67 | none | -26.5% | -29.5% | -42.1% | -26.3% | -26.4% |
| exposure: storm (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.4% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 40; median capture 32%, median share of time held 44%, median round trips 5, median re-buy price vs the previous exit +27.0% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-02-09 → 2022-01-20 | 9.9 | 7 | 43% | +10682% | +643% | 43% | -64% | -24% | +287% | +45% |
| 6857.T | 2012-06-29 → 2026-11-18 | 14.4 | 3 | 8% | +5241% | +38% | 8% | -59% | -16% | +82% | +1691% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 9 | 45% | +5097% | +692% | 52% | -85% | -23% | +191% | +21% |
| SMCI | 2012-01-19 → 2024-04-25 | 12.3 | 4 | 19% | +4601% | +762% | 56% | -72% | -5% | +159% | +42% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 4 | 22% | +2777% | -3% | -1% | -66% | -15% | +13% | +239% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 36% | +2351% | +14% | 4% | -69% | -27% | +37% | +14% |
| AXON | 2015-01-05 → 2025-03-05 | 10.2 | 7 | 29% | +1982% | +40% | 11% | -59% | -18% | +45% | +16% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +232% | 43% | -51% | -14% | +104% | +12% |
| 196170.KQ | 2020-04-08 → 2025-10-22 | 5.5 | 3 | 16% | +1431% | +233% | 44% | -81% | -10% | +284% | +133% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 50% | +1331% | +50% | 15% | -48% | -14% | +46% | +50% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 3 | 9% | +1218% | +3% | 1% | -58% | -9% | +23% | +341% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 7 | 47% | +1184% | +174% | 39% | -34% | -13% | +97% | +17% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 48% | +1178% | +180% | 40% | -48% | -23% | +105% | +27% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 18% | +1130% | +29% | 10% | -56% | -4% | +14% | +210% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 12 | 46% | +986% | +63% | 20% | -51% | -19% | +83% | +17% |
| 003230.KS | 2018-04-20 → 2026-12-23 | 8.7 | 5 | 17% | +962% | +60% | 20% | -60% | -14% | +80% | +65% |
| FIX | 2023-06-15 → 2026-08-07 | 3.1 | 3 | 89% | +953% | +586% | 82% | -46% | -5% | +240% | +24% |
| 402340.KS | 2025-06-03 → 2026-07-22 | 1.1 | 1 | 100% | +943% | +943% | 100% | -40% | +943% | +943% |  |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 54% | +856% | +84% | 27% | -37% | -21% | +43% | +30% |
| APO | 2013-06-21 → 2024-08-08 | 11.1 | 4 | 26% | +819% | +95% | 30% | -57% | -11% | +44% | +26% |
| RKLB | 2024-10-01 → 2026-06-26 | 1.7 | 3 | 48% | +816% | +72% | 24% | -48% | -28% | +102% | +138% |
| URI | 2012-12-24 → 2023-10-25 | 10.8 | 4 | 17% | +797% | +50% | 19% | -64% | -9% | +55% | +15% |
| NFLX | 2014-01-29 → 2021-04-27 | 7.2 | 6 | 43% | +784% | +103% | 32% | -44% | -19% | +136% | +31% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 43; median capture 38%, median share of time held 46%, median round trips 6, median re-buy price vs the previous exit +23.8% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-02-09 → 2022-01-20 | 9.9 | 7 | 43% | +10682% | +643% | 43% | -64% | -24% | +287% | +45% |
| 6857.T | 2012-06-29 → 2026-11-18 | 14.4 | 3 | 8% | +5241% | +38% | 8% | -59% | -16% | +82% | +1691% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 9 | 45% | +5097% | +692% | 52% | -85% | -23% | +191% | +21% |
| SMCI | 2012-01-19 → 2024-04-25 | 12.3 | 4 | 19% | +4601% | +762% | 56% | -72% | -5% | +159% | +42% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| PANW | 2014-02-07 → 2026-11-12 | 12.8 | 12 | 47% | +2844% | +98% | 20% | -48% | -23% | +105% | +25% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 4 | 22% | +2777% | -3% | -1% | -66% | -15% | +13% | +239% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 16 | 41% | +2351% | +29% | 8% | -69% | -27% | +37% | +14% |
| AXON | 2015-01-05 → 2025-03-05 | 10.2 | 7 | 30% | +1982% | +72% | 18% | -59% | -18% | +45% | +11% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| HEI | 2013-01-30 → 2026-12-31 | 13.9 | 10 | 46% | +1739% | +253% | 43% | -58% | -14% | +147% | +15% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +232% | 43% | -51% | -14% | +104% | +12% |
| ASML.AS | 2012-02-14 → 2024-07-30 | 12.5 | 7 | 35% | +1577% | +154% | 33% | -56% | -4% | +116% | +26% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 6 | 24% | +1555% | +105% | 25% | -64% | -9% | +55% | +16% |
| 196170.KQ | 2020-04-08 → 2025-12-11 | 5.7 | 4 | 18% | +1397% | +182% | 38% | -81% | -15% | +284% | +42% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 8 | 51% | +1184% | +149% | 36% | -34% | -13% | +97% | +16% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 48% | +986% | +40% | 14% | -51% | -19% | +83% | +20% |
| UTHR | 2012-07-25 → 2026-07-01 | 13.9 | 6 | 23% | +986% | +96% | 28% | -60% | -8% | +59% | +31% |
| 003230.KS | 2018-04-20 → 2026-12-23 | 8.7 | 6 | 21% | +962% | +192% | 45% | -60% | -14% | +82% | +10% |
| FIX | 2023-06-15 → 2026-08-07 | 3.1 | 3 | 89% | +953% | +586% | 82% | -46% | -5% | +240% | +24% |
| 402340.KS | 2025-06-03 → 2026-07-22 | 1.1 | 1 | 100% | +943% | +943% | 100% | -40% | +943% | +943% |  |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| NFLX | 2014-01-29 → 2022-01-05 | 7.9 | 7 | 45% | +892% | +76% | 25% | -44% | -21% | +136% | +30% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 54% | +856% | +84% | 27% | -37% | -21% | +43% | +30% |
| BKNG | 2012-02-24 → 2025-10-02 | 13.6 | 11 | 37% | +832% | +45% | 17% | -48% | -14% | +45% | +19% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 55; median capture 41%, median share of time held 58%, median round trips 3, median re-buy price vs the previous exit +58.8% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -10%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-02-09 → 2022-01-20 | 9.9 | 4 | 77% | +10682% | +2841% | 72% | -64% | -9% | +766% | +35% |
| 042700.KS | 2014-04-01 → 2026-06-11 | 12.2 | 2 | 17% | +9748% | +30% | 6% | -70% | -30% | +86% | +7457% |
| NVDA | 2017-05-16 → 2026-11-05 | 9.5 | 3 | 67% | +5296% | +309% | 35% | -66% | -14% | +319% | +266% |
| 6857.T | 2012-06-29 → 2026-12-31 | 14.5 | 3 | 18% | +5138% | +125% | 20% | -59% | -16% | +81% | +383% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 4 | 68% | +5097% | +1086% | 63% | -85% | +3% | +234% | +19% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 63% | +4069% | +1421% | 73% | -52% | -27% | +574% | +72% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 50% | +3341% | +636% | 56% | -48% | +63% | +352% | +367% |
| SMCI | 2012-01-19 → 2025-10-29 | 13.8 | 4 | 36% | +3046% | +392% | 46% | -85% | -5% | +158% | +42% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 2 | 26% | +2893% | +298% | 41% | -54% | +22% | +226% | +652% |
| AXON | 2014-01-14 → 2026-05-29 | 12.4 | 7 | 58% | +2383% | +7% | 2% | -60% | -44% | +42% | +70% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 11 | 65% | +2351% | +277% | 41% | -69% | -23% | +311% | +14% |
| TDG | 2012-10-05 → 2025-11-28 | 13.1 | 3 | 47% | +2011% | +141% | 29% | -63% | -18% | +169% | +199% |
| CDNS | 2012-12-20 → 2024-10-31 | 11.9 | 2 | 12% | +1945% | -5% | -2% | -32% | -7% | +1% | +2060% |
| FTAI | 2019-11-05 → 2026-10-30 | 7.0 | 2 | 31% | +1665% | -22% | -8% | -73% | -34% | +19% | +2151% |
| ODFL | 2013-01-08 → 2024-01-31 | 11.1 | 2 | 33% | +1614% | +137% | 30% | -38% | +25% | +89% | +623% |
| PANW | 2014-02-07 → 2025-11-26 | 11.8 | 7 | 76% | +1591% | +387% | 56% | -48% | -23% | +204% | +26% |
| NOW | 2014-01-14 → 2025-10-31 | 11.8 | 7 | 73% | +1495% | +601% | 70% | -51% | -14% | +602% | +12% |
| META | 2013-08-15 → 2026-03-31 | 12.6 | 8 | 61% | +1477% | +190% | 39% | -77% | -15% | +134% | +25% |
| TSLA | 2014-02-13 → 2023-02-28 | 9.0 | 3 | 53% | +1446% | +245% | 45% | -74% | -5% | +281% | +114% |
| NVMI.TA | 2017-09-13 → 2026-09-30 | 9.0 | 3 | 61% | +1419% | +35% | 11% | -52% | -10% | +38% | +236% |
| 196170.KQ | 2020-02-07 → 2025-10-22 | 5.7 | 3 | 37% | +1382% | +96% | 25% | -81% | -10% | +126% | +238% |
| URI | 2012-12-24 → 2025-04-30 | 12.3 | 2 | 39% | +1340% | +146% | 34% | -64% | +49% | +65% | +485% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 70% | +1303% | +567% | 72% | -58% | -16% | +173% | +22% |
| MPWR | 2014-12-09 → 2025-02-28 | 10.2 | 3 | 60% | +1250% | +80% | 23% | -46% | -31% | +178% | +175% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 4 | 30% | +1218% | +68% | 20% | -58% | -9% | +63% | +96% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 2 | 75% | +1184% | +523% | 72% | -34% | +34% | +365% | +106% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 5 | 81% | +1153% | +411% | 64% | -47% | -8% | +140% | +27% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 24% | +1130% | -1% | -1% | -56% | -13% | +9% | +210% |
| APO | 2013-06-21 → 2025-10-31 | 12.4 | 4 | 38% | +1026% | +77% | 24% | -57% | -30% | +76% | +59% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 46; median capture 37%, median share of time held 54%, median round trips 4, median re-buy price vs the previous exit +35.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-02-09 → 2022-01-20 | 9.9 | 4 | 77% | +10682% | +2841% | 72% | -64% | -9% | +766% | +35% |
| 6857.T | 2012-06-29 → 2026-12-31 | 14.5 | 2 | 10% | +5138% | +51% | 10% | -59% | -16% | +81% | +3371% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 5 | 64% | +5097% | +803% | 56% | -85% | +3% | +191% | +25% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 62% | +4069% | +1200% | 69% | -52% | -27% | +406% | +25% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 50% | +3634% | -21% | -6% | -66% | -35% | +54% | +608% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 35% | +3341% | +149% | 26% | -48% | +53% | +63% | +1282% |
| SMCI | 2012-01-19 → 2025-10-29 | 13.8 | 4 | 36% | +3046% | +392% | 46% | -85% | -5% | +158% | +42% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 2 | 26% | +2893% | +298% | 41% | -54% | +22% | +226% | +652% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 11 | 65% | +2351% | +277% | 41% | -69% | -23% | +311% | +14% |
| TDG | 2012-10-05 → 2025-11-28 | 13.1 | 2 | 36% | +2011% | +146% | 29% | -63% | -9% | +169% | +760% |
| FTAI | 2019-11-05 → 2026-10-30 | 7.0 | 2 | 31% | +1665% | -22% | -8% | -73% | -34% | +19% | +2151% |
| AXON | 2015-01-05 → 2026-05-29 | 11.4 | 7 | 54% | +1647% | -25% | -10% | -60% | -44% | +42% | +70% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| NOW | 2014-01-14 → 2025-10-31 | 11.8 | 7 | 73% | +1495% | +601% | 70% | -51% | -14% | +602% | +12% |
| TSLA | 2014-02-13 → 2023-02-28 | 9.0 | 3 | 53% | +1446% | +245% | 45% | -74% | -5% | +281% | +114% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 9 | 51% | +1443% | +179% | 37% | -48% | -23% | +105% | +26% |
| 196170.KQ | 2020-02-07 → 2025-10-22 | 5.7 | 3 | 37% | +1382% | +96% | 25% | -81% | -10% | +126% | +238% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 70% | +1303% | +567% | 72% | -58% | -16% | +173% | +22% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 4 | 20% | +1218% | +12% | 4% | -58% | -9% | +23% | +96% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 2 | 75% | +1184% | +523% | 72% | -34% | +34% | +365% | +106% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 5 | 81% | +1153% | +411% | 64% | -47% | -8% | +140% | +27% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 23% | +1130% | -17% | -7% | -56% | -26% | +9% | +210% |
| APO | 2013-06-21 → 2025-03-06 | 11.7 | 4 | 33% | +1112% | +141% | 35% | -57% | -11% | +90% | +26% |
| 402340.KS | 2025-06-03 → 2026-07-22 | 1.1 | 1 | 100% | +943% | +943% | 100% | -40% | +943% | +943% |  |
| 003230.KS | 2018-04-20 → 2026-12-31 | 8.7 | 3 | 35% | +941% | +18% | 7% | -60% | -31% | +100% | +197% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 63% | +931% | +291% | 58% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 55% | +914% | +651% | 87% | -83% | -7% | +157% | +13% |
| FTNT | 2012-04-09 → 2023-11-30 | 11.6 | 10 | 60% | +843% | +105% | 32% | -51% | -19% | +77% | +20% |
| BKNG | 2012-02-24 → 2025-10-02 | 13.6 | 5 | 27% | +832% | +122% | 36% | -48% | -13% | +61% | +21% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 44; median capture 28%, median share of time held 46%, median round trips 5, median re-buy price vs the previous exit +30.3% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-02-09 → 2022-01-20 | 9.9 | 6 | 57% | +10682% | +1341% | 57% | -64% | -11% | +382% | +35% |
| 6857.T | 2012-06-29 → 2026-12-31 | 14.5 | 3 | 9% | +5138% | +35% | 8% | -59% | -16% | +82% | +1691% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 6 | 57% | +5097% | +2014% | 77% | -85% | -23% | +449% | +22% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 40% | +3634% | -36% | -12% | -66% | -17% | +13% | +230% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 9 | 37% | +2783% | +61% | 14% | -59% | -18% | +45% | +21% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 40% | +2351% | +39% | 10% | -69% | -27% | +74% | +14% |
| SMCI | 2012-01-19 → 2024-10-31 | 12.8 | 4 | 24% | +1638% | +206% | 39% | -75% | -5% | +158% | +42% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +94% | 23% | -77% | -20% | +74% | +22% |
| TSLA | 2014-02-13 → 2022-10-31 | 8.7 | 3 | 43% | +1610% | +352% | 53% | -61% | -5% | +322% | +100% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 59% | +1578% | +300% | 49% | -51% | -14% | +119% | +16% |
| 196170.KQ | 2020-02-07 → 2025-10-22 | 5.7 | 3 | 37% | +1382% | +96% | 25% | -81% | -10% | +126% | +238% |
| XYZ | 2016-12-13 → 2021-11-30 | 5.0 | 4 | 67% | +1381% | +72% | 20% | -62% | -45% | +340% | +32% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 62% | +1331% | +5% | 2% | -48% | -14% | +15% | +70% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 9 | 48% | +1303% | +245% | 47% | -58% | -16% | +108% | +28% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 3 | 9% | +1218% | +3% | 1% | -58% | -9% | +23% | +341% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 6 | 50% | +1184% | +210% | 44% | -34% | -13% | +139% | +19% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 48% | +1178% | +180% | 40% | -48% | -23% | +105% | +27% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 59% | +1153% | +329% | 58% | -47% | -10% | +85% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 18% | +1130% | +29% | 10% | -56% | -4% | +14% | +210% |
| FTAI | 2019-11-05 → 2025-06-30 | 5.7 | 2 | 15% | +974% | -52% | -31% | -73% | -34% | -28% | +2151% |
| 003230.KS | 2018-04-20 → 2026-12-23 | 8.7 | 5 | 23% | +962% | +26% | 10% | -60% | -14% | +47% | +72% |
| FTNT | 2012-04-09 → 2023-09-29 | 11.5 | 10 | 57% | +952% | +136% | 36% | -51% | -19% | +98% | +17% |
| 402340.KS | 2025-06-03 → 2026-07-22 | 1.1 | 1 | 100% | +943% | +943% | 100% | -40% | +943% | +943% |  |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 7 | 41% | +914% | +378% | 68% | -83% | -7% | +91% | +25% |
| FIX | 2023-06-15 → 2026-08-31 | 3.2 | 2 | 90% | +861% | +659% | 90% | -46% | +145% | +210% | +27% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 65% | +856% | +89% | 28% | -37% | -21% | +45% | +29% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 45; median capture 28%, median share of time held 46%, median round trips 5, median re-buy price vs the previous exit +30.0% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-02-09 → 2022-01-20 | 9.9 | 6 | 56% | +10682% | +1360% | 57% | -64% | -11% | +389% | +35% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 6 | 57% | +5097% | +1853% | 75% | -85% | -23% | +407% | +24% |
| 6857.T | 2012-06-29 → 2026-11-20 | 14.4 | 3 | 8% | +4658% | +23% | 5% | -59% | -19% | +82% | +1691% |
| SMCI | 2012-01-19 → 2024-07-24 | 12.5 | 4 | 22% | +4148% | +649% | 54% | -72% | -5% | +158% | +42% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 37% | +3634% | -31% | -10% | -66% | -16% | +13% | +228% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 10 | 37% | +2783% | +16% | 4% | -59% | -20% | +45% | +25% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 40% | +2351% | +39% | 10% | -69% | -27% | +74% | +14% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 39% | +1738% | +385% | 54% | -61% | -5% | +353% | +100% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +94% | 23% | -77% | -20% | +74% | +22% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 59% | +1578% | +300% | 49% | -51% | -14% | +119% | +16% |
| 196170.KQ | 2020-02-07 → 2025-10-22 | 5.7 | 4 | 23% | +1382% | +61% | 18% | -81% | -39% | +204% | +58% |
| XYZ | 2016-12-13 → 2021-11-30 | 5.0 | 5 | 61% | +1381% | +35% | 11% | -62% | -45% | +317% | +30% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 9 | 48% | +1303% | +245% | 47% | -58% | -16% | +108% | +28% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 3 | 9% | +1218% | +3% | 1% | -58% | -9% | +23% | +341% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 6 | 50% | +1184% | +210% | 44% | -34% | -13% | +139% | +19% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 48% | +1178% | +180% | 40% | -48% | -23% | +105% | +27% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 59% | +1153% | +329% | 58% | -47% | -10% | +85% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 18% | +1130% | +29% | 10% | -56% | -4% | +14% | +210% |
| 003230.KS | 2018-04-20 → 2026-12-23 | 8.7 | 5 | 22% | +962% | +12% | 5% | -60% | -14% | +30% | +80% |
| FTNT | 2012-04-09 → 2023-09-29 | 11.5 | 10 | 57% | +952% | +136% | 36% | -51% | -19% | +98% | +17% |
| 402340.KS | 2025-06-03 → 2026-07-22 | 1.1 | 1 | 100% | +943% | +943% | 100% | -40% | +943% | +943% |  |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 7 | 41% | +914% | +378% | 68% | -83% | -7% | +91% | +25% |
| FIX | 2023-06-15 → 2026-08-31 | 3.2 | 2 | 90% | +861% | +659% | 90% | -46% | +145% | +210% | +27% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 65% | +856% | +89% | 28% | -37% | -21% | +45% | +29% |
| APO | 2013-06-21 → 2024-08-08 | 11.1 | 4 | 28% | +819% | +82% | 27% | -57% | -11% | +44% | +26% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 46; median capture 29%, median share of time held 47%, median round trips 5, median re-buy price vs the previous exit +32.4% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-02-09 → 2022-01-20 | 9.9 | 6 | 53% | +10682% | +1115% | 53% | -64% | -11% | +307% | +35% |
| NVDA | 2017-05-16 → 2026-11-05 | 9.5 | 5 | 48% | +5296% | +299% | 35% | -66% | -15% | +187% | +77% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 6 | 60% | +5097% | +3192% | 88% | -85% | -23% | +884% | +18% |
| 6857.T | 2012-06-29 → 2026-11-20 | 14.4 | 4 | 10% | +4658% | +28% | 6% | -59% | -19% | +82% | +348% |
| SMCI | 2012-01-19 → 2024-07-24 | 12.5 | 4 | 21% | +4148% | +628% | 53% | -72% | -5% | +158% | +42% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 7 | 50% | +4069% | +360% | 41% | -52% | -27% | +172% | +42% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| AXON | 2014-01-14 → 2025-03-05 | 11.1 | 9 | 34% | +2860% | -2% | -1% | -59% | -27% | +45% | +21% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 40% | +2351% | +47% | 12% | -69% | -27% | +75% | +14% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 39% | +1738% | +385% | 54% | -61% | -5% | +353% | +100% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 10 | 53% | +1626% | +77% | 20% | -77% | -20% | +71% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +232% | 43% | -51% | -14% | +104% | +12% |
| 196170.KQ | 2020-02-07 → 2025-10-22 | 5.7 | 4 | 23% | +1382% | +61% | 18% | -81% | -39% | +204% | +58% |
| XYZ | 2016-12-13 → 2021-11-30 | 5.0 | 4 | 57% | +1381% | +43% | 13% | -62% | -45% | +317% | +32% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 9 | 48% | +1303% | +245% | 47% | -58% | -16% | +108% | +28% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 3 | 9% | +1218% | +3% | 1% | -58% | -9% | +23% | +341% |
| AMZN | 2012-12-04 → 2021-08-17 | 8.7 | 6 | 50% | +1184% | +210% | 44% | -34% | -13% | +139% | +19% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 53% | +1178% | +125% | 32% | -48% | -23% | +54% | +28% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 18% | +1130% | +29% | 10% | -56% | -4% | +14% | +210% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 12 | 50% | +986% | +78% | 24% | -51% | -19% | +97% | +17% |
| 003230.KS | 2018-04-20 → 2026-12-23 | 8.7 | 5 | 19% | +962% | +38% | 14% | -60% | -14% | +60% | +69% |
| ODFL | 2013-09-25 → 2023-05-09 | 9.6 | 2 | 19% | +962% | +49% | 17% | -38% | -6% | +59% | +613% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 7 | 41% | +914% | +378% | 68% | -83% | -7% | +91% | +25% |
| FIX | 2023-06-15 → 2026-08-31 | 3.2 | 2 | 90% | +861% | +659% | 90% | -46% | +145% | +210% | +27% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 64% | +856% | +95% | 30% | -37% | -21% | +50% | +29% |
| 402340.KS | 2025-06-03 → 2026-07-24 | 1.1 | 1 | 100% | +844% | +844% | 100% | -42% | +844% | +844% |  |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 24, 2013: 33, 2014: 34, 2015: 50, 2016: 44, 2017: 39, 2018: 40, 2019: 45, 2020: 46, 2021: 51, 2022: 59, 2023: 43, 2024: 51, 2025: 61, 2026: 57. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AXON | 2013-10-31 | 2026-04-30 | 82 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| MPWR | 2014-11-28 | 2025-01-31 | 80 | 2014, 2015, 2016, 2017, 2018, 2020, 2021, 2022, 2024, 2025 |
| ANET | 2017-07-31 | 2026-12-31 | 78 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| NVDA | 2017-04-28 | 2026-08-31 | 76 | 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026 |
| TDG | 2012-11-30 | 2025-10-31 | 75 | 2012, 2013, 2014, 2015, 2016, 2017, 2019, 2020, 2024, 2025 |
| AVGO | 2014-11-28 | 2026-12-31 | 73 | 2014, 2015, 2016, 2017, 2018, 2023, 2024, 2025, 2026 |
| 2382.HK | 2014-04-30 | 2021-11-30 | 70 | 2014, 2015, 2016, 2017, 2018, 2019, 2021 |
| DXCM | 2014-03-31 | 2022-03-31 | 69 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| SHOP.TO | 2017-12-29 | 2026-06-30 | 69 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| AMZN | 2013-02-28 | 2021-04-30 | 65 | 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| URI | 2012-12-31 | 2025-03-31 | 63 | 2012, 2013, 2014, 2015, 2018, 2022, 2023, 2024, 2025 |
| GMAB.CO | 2014-01-31 | 2022-01-31 | 62 | 2014, 2015, 2016, 2017, 2018, 2021, 2022 |
| MELI | 2017-07-31 | 2024-12-31 | 62 | 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| CPRT | 2017-05-31 | 2024-10-31 | 59 | 2017, 2018, 2019, 2020, 2021, 2023, 2024 |
| VEEV | 2017-03-31 | 2022-01-31 | 59 | 2017, 2018, 2019, 2020, 2021, 2022 |
| NOW | 2015-04-30 | 2025-09-30 | 59 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| PANW | 2015-07-31 | 2025-07-31 | 58 | 2015, 2016, 2022, 2023, 2024, 2025 |
| NVMI.TA | 2017-10-31 | 2026-08-31 | 57 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| META | 2015-01-30 | 2026-02-27 | 54 | 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| FTNT | 2012-11-30 | 2023-10-31 | 54 | 2012, 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| TSLA | 2013-11-29 | 2023-01-31 | 52 | 2013, 2014, 2015, 2020, 2021, 2022, 2023 |
| NFLX | 2014-04-30 | 2020-01-31 | 51 | 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| ADBE | 2017-02-28 | 2021-04-30 | 51 | 2017, 2018, 2019, 2020, 2021 |
| REGN | 2012-11-30 | 2024-03-29 | 51 | 2012, 2013, 2014, 2015, 2016, 2023, 2024 |
| 0700.HK | 2014-12-31 | 2019-01-31 | 50 | 2014, 2015, 2016, 2017, 2018, 2019 |
| KLAC | 2012-11-30 | 2023-10-31 | 49 | 2012, 2017, 2018, 2020, 2021, 2022, 2023 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| 068270.KS | 2012-11-30 | 2019-04-30 | 44 | 2012, 2013, 2016, 2017, 2018, 2019 |
| NTRA | 2021-01-29 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| PWR | 2023-05-31 | 2026-12-31 | 44 | 2023, 2024, 2025, 2026 |
| 003230.KS | 2018-04-30 | 2026-12-31 | 44 | 2018, 2019, 2024, 2025, 2026 |
| TEAM | 2018-09-28 | 2022-02-28 | 42 | 2018, 2019, 2020, 2021, 2022 |
| FTAI | 2018-06-29 | 2026-09-30 | 41 | 2018, 2023, 2024, 2025, 2026 |
| ODFL | 2012-11-30 | 2023-12-29 | 40 | 2012, 2013, 2015, 2022, 2023 |
| BX | 2014-03-31 | 2023-04-28 | 40 | 2014, 2015, 2021, 2022, 2023 |
| 196170.KQ | 2019-11-29 | 2026-07-31 | 40 | 2019, 2020, 2021, 2024, 2025, 2026 |
| 6857.T | 2020-01-31 | 2026-12-31 | 37 | 2020, 2021, 2025, 2026 |
| APO | 2014-01-31 | 2025-09-30 | 37 | 2014, 2020, 2023, 2024, 2025 |
| TWLO | 2019-04-30 | 2022-04-29 | 37 | 2019, 2020, 2021, 2022 |
| XYZ | 2018-10-31 | 2022-05-31 | 36 | 2018, 2019, 2020, 2021, 2022 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 13, 2013: 21, 2014: 23, 2015: 40, 2016: 35, 2017: 30, 2018: 34, 2019: 31, 2020: 31, 2021: 39, 2022: 39, 2023: 18, 2024: 31, 2025: 46, 2026: 44. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| 2382.HK | 2014-04-30 | 2021-11-30 | 70 | 2014, 2015, 2016, 2017, 2018, 2019, 2021 |
| DXCM | 2014-03-31 | 2022-03-31 | 69 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| AXON | 2014-11-28 | 2026-04-30 | 69 | 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| AMZN | 2013-02-28 | 2021-04-30 | 65 | 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| ANET | 2017-07-31 | 2026-12-31 | 63 | 2017, 2018, 2019, 2024, 2025, 2026 |
| MELI | 2017-07-31 | 2024-12-31 | 62 | 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| NVDA | 2017-07-31 | 2026-08-31 | 60 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| TDG | 2012-11-30 | 2025-10-31 | 60 | 2012, 2013, 2014, 2015, 2016, 2017, 2020, 2025 |
| SHOP.TO | 2018-10-31 | 2026-06-30 | 59 | 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| VEEV | 2017-05-31 | 2022-01-31 | 57 | 2017, 2018, 2019, 2020, 2021, 2022 |
| AVGO | 2015-04-30 | 2026-12-31 | 56 | 2015, 2016, 2017, 2018, 2025, 2026 |
| NOW | 2015-07-31 | 2025-09-30 | 56 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| TSLA | 2013-11-29 | 2023-01-31 | 52 | 2013, 2014, 2015, 2020, 2021, 2022, 2023 |
| NFLX | 2014-04-30 | 2020-01-31 | 51 | 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| MPWR | 2015-09-30 | 2022-11-30 | 51 | 2015, 2016, 2017, 2018, 2021, 2022 |
| 0700.HK | 2015-04-30 | 2019-01-31 | 46 | 2015, 2016, 2017, 2018, 2019 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| NTRA | 2021-01-29 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| 003230.KS | 2018-04-30 | 2026-12-31 | 44 | 2018, 2019, 2024, 2025, 2026 |
| PWR | 2023-05-31 | 2026-12-31 | 44 | 2023, 2024, 2025, 2026 |
| ADBE | 2017-12-29 | 2021-04-30 | 41 | 2017, 2018, 2019, 2020, 2021 |
| CPRT | 2017-07-31 | 2020-10-30 | 40 | 2017, 2018, 2019, 2020 |
| FTAI | 2018-06-29 | 2026-09-30 | 40 | 2018, 2024, 2025, 2026 |
| REGN | 2012-12-31 | 2016-03-31 | 40 | 2012, 2013, 2014, 2015, 2016 |
| TEAM | 2018-12-31 | 2022-02-28 | 39 | 2018, 2019, 2020, 2021, 2022 |
| 196170.KQ | 2019-11-29 | 2026-07-31 | 38 | 2019, 2020, 2021, 2024, 2025, 2026 |
| TWLO | 2019-04-30 | 2022-04-29 | 37 | 2019, 2020, 2021, 2022 |
| INCY | 2014-04-30 | 2017-03-31 | 36 | 2014, 2015, 2016, 2017 |
| XYZ | 2018-10-31 | 2022-05-31 | 36 | 2018, 2019, 2020, 2021, 2022 |
| 068270.KS | 2012-11-30 | 2019-04-30 | 35 | 2012, 2013, 2016, 2017, 2018, 2019 |
| SMCI | 2015-02-27 | 2025-08-29 | 35 | 2015, 2016, 2024, 2025 |
| HTHT | 2016-11-30 | 2019-09-30 | 35 | 2016, 2017, 2018, 2019 |
| FTNT | 2015-11-30 | 2023-10-31 | 35 | 2015, 2016, 2020, 2021, 2022, 2023 |
| CNC | 2012-11-30 | 2016-12-30 | 35 | 2012, 2013, 2014, 2015, 2016 |
| PANW | 2015-11-30 | 2025-05-30 | 34 | 2015, 2016, 2022, 2023, 2024, 2025 |
| GMAB.CO | 2015-03-31 | 2021-10-29 | 31 | 2015, 2016, 2017, 2018, 2021 |
| META | 2015-09-30 | 2018-01-31 | 29 | 2015, 2016, 2017, 2018 |
| ILMN | 2014-04-30 | 2019-09-30 | 28 | 2014, 2015, 2016, 2019 |
| ULTA | 2012-11-30 | 2017-09-29 | 28 | 2012, 2013, 2016, 2017 |
| SE | 2020-12-31 | 2026-05-29 | 27 | 2020, 2021, 2022, 2025, 2026 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 10, 2013: 17, 2014: 18, 2015: 21, 2016: 19, 2017: 20, 2018: 22, 2019: 16, 2020: 17, 2021: 16, 2022: 19, 2023: 18, 2024: 21, 2025: 20, 2026: 18. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| 2382.HK | 2014-04-30 | 2018-08-31 | 44 | 2014, 2015, 2016, 2017, 2018 |
| DXCM | 2014-03-31 | 2020-09-30 | 40 | 2014, 2015, 2016, 2019, 2020 |
| TSLA | 2013-11-29 | 2023-01-31 | 40 | 2013, 2014, 2015, 2020, 2021, 2022, 2023 |
| SHOP.TO | 2018-10-31 | 2021-12-31 | 39 | 2018, 2019, 2020, 2021 |
| NVDA | 2017-07-31 | 2025-03-31 | 37 | 2017, 2018, 2021, 2022, 2024, 2025 |
| 196170.KQ | 2019-11-29 | 2025-01-31 | 31 | 2019, 2020, 2021, 2024, 2025 |
| VEEV | 2017-05-31 | 2020-10-30 | 30 | 2017, 2018, 2019, 2020 |
| HTHT | 2016-11-30 | 2019-03-29 | 28 | 2016, 2017, 2018, 2019 |
| ANET | 2017-08-31 | 2024-09-30 | 26 | 2017, 2018, 2024 |
| FIX | 2023-03-31 | 2026-11-30 | 26 | 2023, 2024, 2025, 2026 |
| 003230.KS | 2018-04-30 | 2026-02-27 | 26 | 2018, 2024, 2025, 2026 |
| AVGO | 2015-04-30 | 2017-10-31 | 25 | 2015, 2016, 2017 |
| AXON | 2014-12-31 | 2025-06-30 | 25 | 2014, 2015, 2019, 2020, 2024, 2025 |
| 068270.KS | 2016-01-29 | 2019-02-28 | 25 | 2016, 2018, 2019 |
| PLTR | 2024-10-31 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| ULTA | 2012-11-30 | 2017-05-31 | 24 | 2012, 2013, 2016, 2017 |
| NFLX | 2014-04-30 | 2019-04-30 | 23 | 2014, 2016, 2017, 2018, 2019 |
| FTNT | 2021-12-31 | 2023-08-31 | 21 | 2021, 2022, 2023 |
| MELI | 2017-07-31 | 2021-02-26 | 21 | 2017, 2018, 2019, 2020, 2021 |
| TFII.TO | 2012-11-30 | 2023-04-28 | 20 | 2012, 2013, 2022, 2023 |
| TWLO | 2019-04-30 | 2020-11-30 | 20 | 2019, 2020 |
| TEAM | 2018-12-31 | 2020-06-30 | 19 | 2018, 2019, 2020 |
| REGN | 2012-12-31 | 2015-01-30 | 19 | 2012, 2013, 2014, 2015 |
| TDG | 2012-11-30 | 2020-02-28 | 19 | 2012, 2013, 2014, 2020 |
| CRDO | 2025-05-30 | 2026-10-30 | 18 | 2025, 2026 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| SMCI | 2015-02-27 | 2025-03-31 | 17 | 2015, 2016, 2024, 2025 |
| FTAI | 2024-01-31 | 2025-05-30 | 17 | 2024, 2025 |
| XYZ | 2018-10-31 | 2021-10-29 | 16 | 2018, 2019, 2021 |
| GMAB.CO | 2015-03-31 | 2017-09-29 | 16 | 2015, 2016, 2017 |
| INCY | 2014-08-29 | 2015-11-30 | 16 | 2014, 2015 |
| SE | 2020-12-31 | 2022-02-28 | 15 | 2020, 2021, 2022 |
| PANW | 2015-11-30 | 2023-01-31 | 15 | 2015, 2016, 2022, 2023 |
| 012450.KS | 2023-12-29 | 2026-04-30 | 15 | 2023, 2024, 2025, 2026 |
| NOW | 2018-09-28 | 2020-10-30 | 15 | 2018, 2019, 2020 |
| 298040.KS | 2025-10-31 | 2026-12-31 | 15 | 2025, 2026 |
| AMZN | 2016-04-29 | 2018-08-31 | 15 | 2016, 2017, 2018 |
| 003670.KS | 2022-04-29 | 2024-03-29 | 15 | 2022, 2023, 2024 |
| CVNA | 2020-07-31 | 2022-02-28 | 14 | 2020, 2021, 2022 |
| BE | 2022-02-28 | 2026-12-31 | 14 | 2022, 2026 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 10, 2013: 17, 2014: 18, 2015: 21, 2016: 19, 2017: 20, 2018: 22, 2019: 16, 2020: 17, 2021: 16, 2022: 19, 2023: 18, 2024: 21, 2025: 20, 2026: 18. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| 2382.HK | 2014-04-30 | 2018-08-31 | 44 | 2014, 2015, 2016, 2017, 2018 |
| DXCM | 2014-03-31 | 2020-09-30 | 40 | 2014, 2015, 2016, 2019, 2020 |
| TSLA | 2013-11-29 | 2023-01-31 | 40 | 2013, 2014, 2015, 2020, 2021, 2022, 2023 |
| SHOP.TO | 2018-10-31 | 2021-12-31 | 39 | 2018, 2019, 2020, 2021 |
| NVDA | 2017-07-31 | 2025-03-31 | 37 | 2017, 2018, 2021, 2022, 2024, 2025 |
| 196170.KQ | 2019-11-29 | 2025-01-31 | 31 | 2019, 2020, 2021, 2024, 2025 |
| VEEV | 2017-05-31 | 2020-10-30 | 30 | 2017, 2018, 2019, 2020 |
| HTHT | 2016-11-30 | 2019-03-29 | 28 | 2016, 2017, 2018, 2019 |
| ANET | 2017-08-31 | 2024-09-30 | 26 | 2017, 2018, 2024 |
| FIX | 2023-03-31 | 2026-11-30 | 26 | 2023, 2024, 2025, 2026 |
| 003230.KS | 2018-04-30 | 2026-02-27 | 26 | 2018, 2024, 2025, 2026 |
| AVGO | 2015-04-30 | 2017-10-31 | 25 | 2015, 2016, 2017 |
| AXON | 2014-12-31 | 2025-06-30 | 25 | 2014, 2015, 2019, 2020, 2024, 2025 |
| 068270.KS | 2016-01-29 | 2019-02-28 | 25 | 2016, 2018, 2019 |
| PLTR | 2024-10-31 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| ULTA | 2012-11-30 | 2017-05-31 | 24 | 2012, 2013, 2016, 2017 |
| NFLX | 2014-04-30 | 2019-04-30 | 23 | 2014, 2016, 2017, 2018, 2019 |
| FTNT | 2021-12-31 | 2023-08-31 | 21 | 2021, 2022, 2023 |
| MELI | 2017-07-31 | 2021-02-26 | 21 | 2017, 2018, 2019, 2020, 2021 |
| TFII.TO | 2012-11-30 | 2023-04-28 | 20 | 2012, 2013, 2022, 2023 |
| TWLO | 2019-04-30 | 2020-11-30 | 20 | 2019, 2020 |
| TEAM | 2018-12-31 | 2020-06-30 | 19 | 2018, 2019, 2020 |
| REGN | 2012-12-31 | 2015-01-30 | 19 | 2012, 2013, 2014, 2015 |
| TDG | 2012-11-30 | 2020-02-28 | 19 | 2012, 2013, 2014, 2020 |
| CRDO | 2025-05-30 | 2026-10-30 | 18 | 2025, 2026 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| SMCI | 2015-02-27 | 2025-03-31 | 17 | 2015, 2016, 2024, 2025 |
| FTAI | 2024-01-31 | 2025-05-30 | 17 | 2024, 2025 |
| XYZ | 2018-10-31 | 2021-10-29 | 16 | 2018, 2019, 2021 |
| GMAB.CO | 2015-03-31 | 2017-09-29 | 16 | 2015, 2016, 2017 |
| INCY | 2014-08-29 | 2015-11-30 | 16 | 2014, 2015 |
| SE | 2020-12-31 | 2022-02-28 | 15 | 2020, 2021, 2022 |
| PANW | 2015-11-30 | 2023-01-31 | 15 | 2015, 2016, 2022, 2023 |
| 012450.KS | 2023-12-29 | 2026-04-30 | 15 | 2023, 2024, 2025, 2026 |
| NOW | 2018-09-28 | 2020-10-30 | 15 | 2018, 2019, 2020 |
| 298040.KS | 2025-10-31 | 2026-12-31 | 15 | 2025, 2026 |
| AMZN | 2016-04-29 | 2018-08-31 | 15 | 2016, 2017, 2018 |
| 003670.KS | 2022-04-29 | 2024-03-29 | 15 | 2022, 2023, 2024 |
| CVNA | 2020-07-31 | 2022-02-28 | 14 | 2020, 2021, 2022 |
| BE | 2022-02-28 | 2026-12-31 | 14 | 2022, 2026 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 10, 2013: 20, 2014: 19, 2015: 21, 2016: 19, 2017: 21, 2018: 18, 2019: 18, 2020: 19, 2021: 17, 2022: 27, 2023: 26, 2024: 23, 2025: 18, 2026: 19. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| SHOP.TO | 2017-12-29 | 2021-11-30 | 45 | 2017, 2018, 2019, 2020, 2021 |
| NVDA | 2017-04-28 | 2025-03-31 | 45 | 2017, 2018, 2021, 2022, 2023, 2024, 2025 |
| DXCM | 2014-03-31 | 2020-09-30 | 39 | 2014, 2015, 2016, 2019, 2020 |
| GMAB.CO | 2014-01-31 | 2017-09-29 | 39 | 2014, 2015, 2016, 2017 |
| TSLA | 2013-11-29 | 2022-09-30 | 39 | 2013, 2014, 2015, 2020, 2021, 2022 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 38 | 2014, 2015, 2016, 2017, 2018 |
| ANET | 2017-08-31 | 2024-04-30 | 33 | 2017, 2018, 2022, 2023, 2024 |
| 196170.KQ | 2019-12-31 | 2025-01-31 | 30 | 2019, 2020, 2021, 2024, 2025 |
| AVGO | 2014-11-28 | 2023-12-29 | 30 | 2014, 2015, 2016, 2017, 2023 |
| HTHT | 2016-11-30 | 2019-03-29 | 27 | 2016, 2017, 2018, 2019 |
| 068270.KS | 2016-01-29 | 2019-02-28 | 27 | 2016, 2017, 2018, 2019 |
| VEEV | 2017-03-31 | 2020-09-30 | 25 | 2017, 2018, 2019, 2020 |
| PLTR | 2024-10-31 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| PANW | 2015-07-31 | 2023-11-30 | 23 | 2015, 2016, 2022, 2023 |
| 003230.KS | 2018-04-30 | 2026-02-27 | 22 | 2018, 2024, 2025, 2026 |
| AXON | 2013-10-31 | 2020-01-31 | 22 | 2013, 2014, 2015, 2019, 2020 |
| NFLX | 2014-04-30 | 2019-04-30 | 22 | 2014, 2016, 2017, 2018, 2019 |
| TEAM | 2018-09-28 | 2020-05-29 | 20 | 2018, 2019, 2020 |
| FIX | 2023-03-31 | 2026-11-30 | 20 | 2023, 2024, 2026 |
| TWLO | 2019-04-30 | 2020-11-30 | 20 | 2019, 2020 |
| FTNT | 2019-02-28 | 2023-04-28 | 19 | 2019, 2021, 2022, 2023 |
| GILD | 2013-03-29 | 2014-10-31 | 19 | 2013, 2014 |
| MELI | 2017-07-31 | 2021-01-29 | 18 | 2017, 2018, 2019, 2020, 2021 |
| ULTA | 2012-11-30 | 2023-03-31 | 18 | 2012, 2013, 2016, 2017, 2022, 2023 |
| URI | 2012-12-31 | 2024-03-29 | 18 | 2012, 2013, 2014, 2022, 2023, 2024 |
| APP | 2024-11-29 | 2026-05-29 | 18 | 2024, 2025, 2026 |
| FTAI | 2023-12-29 | 2025-05-30 | 17 | 2023, 2024, 2025 |
| CRDO | 2025-02-28 | 2026-10-30 | 17 | 2025, 2026 |
| REGN | 2012-11-30 | 2014-02-28 | 16 | 2012, 2013, 2014 |
| RKLB | 2025-05-30 | 2026-09-30 | 16 | 2025, 2026 |
| 267260.KS | 2024-12-31 | 2026-02-27 | 15 | 2024, 2025, 2026 |
| 298040.KS | 2025-10-31 | 2026-12-31 | 15 | 2025, 2026 |
| VRT | 2024-04-30 | 2025-06-30 | 15 | 2024, 2025 |
| TFII.TO | 2013-01-31 | 2023-03-31 | 15 | 2013, 2022, 2023 |
| AMZN | 2016-04-29 | 2017-05-31 | 14 | 2016, 2017 |
| 090430.KS | 2015-05-29 | 2016-06-30 | 14 | 2015, 2016 |
| INCY | 2014-08-29 | 2015-09-30 | 14 | 2014, 2015 |
| SE | 2020-12-31 | 2022-01-31 | 14 | 2020, 2021, 2022 |
| XYZ | 2018-10-31 | 2021-10-29 | 14 | 2018, 2019, 2021 |
| CVNA | 2020-08-31 | 2022-02-28 | 13 | 2020, 2021, 2022 |

**Stock-level V-shape channel** (the storm rule's credit gate — HY OAS +1.5 points since the index peak, then 5% under its 1-month high — with each stock's own confirmation, stop and exit; a fall of 25%+ from the stock's own peak; one trade per stock per episode). Leverage variants: 1x all; 2x on the list's quality top quartile; 2x all; 3x top quartile; 3x top quartile + 2x rest; stop-sized (3x if the stop is within 5%, else 2x).

Episodes for G15.Q75.G67 (names on the list at entry; returns unlevered, per trade):

| Episode (index peak) | Trades | via third / double bottom | Median fall | Median stop gap | Win rate | Avg return | Median return | Stopped | Exit at peak | Kept on at 1x after | Top-quartile names | Median days |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018-08-29 | 19 | 11 / 8 | 43% | 6.4% | 58% | +17.5% | +15.8% | 8 | 10 | 7 | 2 | 93 |
| 2020-02-19 | 30 | 24 / 6 | 37% | 6.8% | 63% | +20.1% | +23.4% | 11 | 19 | 10 | 8 | 22 |
| 2025-02-19 | 31 | 21 / 10 | 41% | 5.3% | 48% | +19.2% | -1.4% | 16 | 14 | 11 | 8 | 35 |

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
| 2018-08-29 | 6669.TW | 4.34 (2018-06-18) | 1.61 (2018-10-11) | 63% | third | 2019-01-11, 2.69 | 6.4% | 2019-10-14, 4.39 | peak | +63.3% |  | 1x |
| 2018-08-29 | SCHW | 52.95 (2018-05-22) | 34.17 (2018-12-24) | 35% | third | 2019-01-17, 41.91 | 3.5% | 2019-02-07, 40.36 | stop | -3.7% |  | 1x |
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
| 2020-02-19 | 196170.KQ | 17.77 (2020-02-14) | 10.02 (2020-03-19) | 44% | third | 2020-03-31, 14.32 | 12.0% | 2020-05-04, 20.76 | peak | +45.0% |  | 1x |
| 2020-02-19 | 035420.KS | 160.88 (2020-01-16) | 110.82 (2020-03-23) | 31% | third | 2020-03-31, 135.12 | 5.6% | 2020-05-06, 168.70 | peak | +24.9% |  | 1x |
| 2020-02-19 | NTRA | 40.40 (2019-11-19) | 17.27 (2020-03-18) | 57% | third | 2020-03-31, 29.86 | 16.3% | 2020-05-07, 43.51 | peak | +45.7% |  | 1x |
| 2020-02-19 | 3690.HK | 14.67 (2020-01-15) | 9.33 (2020-03-19) | 36% | third | 2020-03-31, 12.08 | 8.0% | 2020-05-13, 15.24 | peak | +26.2% |  | 1x |
| 2020-02-19 | 035720.KS | 31.74 (2020-02-19) | 21.22 (2020-03-19) | 33% | third | 2020-04-03, 25.52 | 3.1% | 2020-05-06, 32.48 | peak | +27.2% |  | 1x |
| 2020-02-19 | WDAY | 224.30 (2019-07-11) | 113.87 (2020-03-18) | 49% | db | 2020-04-08, 142.11 | 18.3% | 2020-08-28, 243.88 | peak | +71.6% | yes | 2x |
| 2020-02-19 | FIX | 55.35 (2019-04-16) | 28.96 (2020-03-23) | 48% | db | 2020-04-09, 36.58 | 17.2% | 2020-04-20, 29.82 | stop | -18.5% |  | 1x |
| 2020-02-19 | META | 220.94 (2020-01-29) | 144.51 (2020-03-16) | 35% | third | 2020-04-09, 173.40 | 2.0% | 2020-04-21, 169.05 | stop | -2.5% |  | 1x |
| 2020-02-19 | XYZ | 85.24 (2020-02-19) | 38.09 (2020-03-20) | 55% | third | 2020-04-09, 59.21 | 9.1% | 2020-06-02, 88.00 | peak | +48.6% |  | 1x |
| 2020-02-19 | CRM | 188.73 (2020-02-19) | 121.63 (2020-03-16) | 36% | third | 2020-04-09, 151.23 | 4.8% | 2020-07-06, 193.47 | peak | +27.9% | yes | 2x |
| 2020-02-19 | NOW | 71.54 (2020-02-19) | 49.91 (2020-04-03) | 30% | third | 2020-04-15, 59.18 | 3.5% | 2020-05-05, 74.13 | peak | +25.3% | yes | 2x |
| 2020-02-19 | INSM | 33.98 (2020-02-05) | 13.63 (2020-03-23) | 60% | db | 2020-04-17, 19.33 | 27.0% | 2020-09-16, 34.50 | peak | +78.5% |  | 1x |
| 2020-02-19 | P | 23.38 (2019-04-03) | 8.76 (2020-03-18) | 63% | third | 2020-04-27, 14.24 | 4.3% | 2020-05-01, 13.37 | stop | -6.1% |  | 1x |
| 2020-02-19 | FUTU | 17.90 (2019-04-01) | 8.02 (2020-03-23) | 55% | third | 2020-05-11, 11.83 | 4.3% | 2020-06-02, 18.22 | peak | +54.1% |  | 1x |
| 2025-02-19 | 196170.KQ | 245.06 (2024-11-11) | 176.79 (2025-04-07) | 28% | db | 2025-04-11, 198.23 | 9.3% | 2025-05-16, 174.67 | stop | -11.9% | yes | 2x |
| 2025-02-19 | CRWD | 113.84 (2025-02-18) | 77.21 (2025-03-10) | 32% | third | 2025-04-11, 94.47 | 5.3% | 2025-05-23, 113.90 | peak | +20.6% |  | 1x |
| 2025-02-19 | NTRA | 177.00 (2025-02-05) | 132.23 (2025-04-08) | 25% | third | 2025-04-14, 148.45 | 0.9% | 2025-04-21, 142.23 | stop | -4.2% |  | 1x |
| 2025-02-19 | TOST | 43.54 (2024-11-29) | 30.03 (2025-04-08) | 31% | third | 2025-04-15, 34.85 | 0.9% | 2025-04-16, 34.29 | stop | -1.6% |  | 1x |
| 2025-02-19 | PLTR | 124.62 (2025-02-18) | 74.01 (2025-04-04) | 41% | third | 2025-04-15, 98.40 | 7.6% | 2025-04-21, 90.80 | stop | -7.7% | yes | 2x |
| 2025-02-19 | ZS | 242.49 (2024-02-27) | 174.67 (2025-04-04) | 28% | third | 2025-04-15, 204.64 | 3.6% | 2025-04-21, 193.70 | stop | -5.3% | yes | 2x |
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
| 2025-02-19 | ANET | 129.82 (2025-01-22) | 64.37 (2025-04-04) | 50% | third | 2025-05-02, 91.02 | 5.3% | 2025-08-06, 138.78 | peak | +52.5% | yes | 2x |
| 2025-02-19 | NET | 176.50 (2025-02-13) | 97.08 (2025-04-04) | 45% | third | 2025-05-05, 124.64 | 0.9% | 2025-05-06, 122.29 | stop | -1.9% |  | 1x |
| 2025-02-19 | AFRM | 80.98 (2025-02-18) | 35.75 (2025-04-04) | 56% | third | 2025-05-05, 52.09 | 2.4% | 2025-05-09, 46.41 | stop | -10.9% | yes | 2x |
| 2025-02-19 | DDOG | 168.65 (2024-12-06) | 87.00 (2025-04-08) | 48% | db | 2025-05-08, 109.22 | 18.6% | 2025-11-06, 190.82 | peak | +74.7% | yes | 2x |
| 2025-02-19 | IOT | 60.96 (2025-02-18) | 33.46 (2025-04-04) | 45% | third | 2025-05-09, 43.30 | 1.6% | 2025-06-10, 41.94 | stop | -3.1% |  | 1x |
| 2025-02-19 | ALAB | 145.81 (2024-12-26) | 52.94 (2025-04-04) | 64% | db | 2025-05-12, 80.28 | 32.2% | 2025-08-06, 174.39 | peak | +117.2% |  | 1x |
| 2025-02-19 | PDD | 157.57 (2024-05-24) | 88.35 (2025-04-10) | 44% | third | 2025-05-13, 119.45 | 6.7% | 2025-05-27, 102.98 | stop | -13.8% |  | 1x |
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
| NFLX | 2015 | 2011-12-30 | 2013-10-31 | +2807% |
| TSLA | 2020 | 2014-02-28 | 2014-02-28 | +2902% |
| SMCI | 2023 | 2014-04-30 | 2014-05-30 | +5426% |
| PLTR | 2024 | 2021-10-29 | 2023-05-31 | +1347% |
| CRDO | 2025 | 2023-03-31 | 2025-06-30 | +227% |
| ALAB | 2025 | 2025-01-31 | 2025-07-31 | +253% |
| MU | 2025 | 2014-01-31 | 2014-01-31 | +5301% |
| SNDK | 2026 | 2026-05-29 | 2026-05-29 | +38% |
| NOW | 2016 | 2015-08-31 | 2015-11-30 | +1245% |
| CRWD | 2020 | 2020-06-30 | 2020-06-30 | +1012% |
| DDOG | 2020 | 2020-07-31 | 2020-09-30 | +187% |
| AXON | 2021 | 2012-11-30 | 2012-11-30 | +10444% |
| FICO | 2021 | 2015-04-30 | 2015-04-30 | +2597% |
| APP | 2024 | 2023-11-30 | 2024-02-29 | +1128% |
| VRT | 2023 | 2023-10-31 | 2023-10-31 | +861% |
| FIX | 2023 | 2015-07-31 | 2015-07-31 | +7928% |
| PWR | 2022 | 2012-05-31 | 2012-05-31 | +3446% |
| CLS.TO | 2024 | 2025-07-31 | 2025-07-31 | +135% |
| SHOP.TO | 2017 | 2016-03-31 | 2017-01-31 | +3461% |
| MELI | 2017 | 2011-12-30 | 2012-03-30 | +2643% |
| LLY | 2023 | 2020-05-29 | 2020-05-29 | +911% |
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
| ORLY | 2015 | 2012-02-29 | 2012-03-30 | +1670% |
| MA | 2015 | 2011-12-30 | 2011-12-30 | +1903% |
| ADBE | 2016 | 2012-01-31 | 2012-01-31 | +2124% |
| ISRG | 2018 | 2011-12-30 | 2011-12-30 | +1087% |
| MSFT | 2016 | 2013-10-31 | 2013-10-31 | +1818% |

## 6. Data coverage

- FMP symbols requested: 780; with income statements: 779; with ≥ 40 quarters (10y): 698; median first quarter: 1999-03-31; median earnings rows: 108
- Tickers with usable quarters: 779; median quarters per ticker: 107; earliest usable quarter overall: 1985-01-31

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
