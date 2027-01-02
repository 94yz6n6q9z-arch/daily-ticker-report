# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-02 07:15 UTC · 181 month-ends 2011-12-30 → 2026-12-31 · 781 tickers with prices · 803 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8095 | +0.6% | +2.2% | +4.7% | +10.9% | 53% | +24.1% | +2.6% |
| 2 | 8343 | +0.3% | +0.8% | +2.1% | +5.5% | 53% | +18.8% | -2.8% |
| 3 | 8442 | +0.4% | +1.0% | +1.9% | +4.4% | 51% | +17.7% | -3.8% |
| 4 | 8475 | +0.4% | +1.2% | +2.6% | +5.8% | 54% | +19.1% | -2.4% |
| 5 | 8455 | +0.6% | +1.7% | +3.0% | +6.3% | 54% | +19.6% | -2.0% |
| 6 | 8346 | +0.6% | +1.9% | +4.0% | +8.2% | 56% | +21.6% | -0.1% |
| 7 | 8383 | +0.5% | +1.9% | +3.9% | +8.8% | 56% | +22.1% | +0.6% |
| 8 | 8273 | +0.7% | +2.3% | +4.5% | +8.9% | 54% | +22.2% | +0.7% |
| 9 | 8194 | +0.8% | +2.1% | +4.7% | +10.6% | 57% | +23.9% | +2.3% |
| 10 | 8029 | +1.0% | +3.2% | +6.6% | +13.5% | 57% | +26.9% | +5.3% |

Top decile minus bottom decile, 12M excess return: **+2.6 pp**; rank correlation of decile vs 12M excess: **0.55**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 76631 | 15.6% | 4.1% | 4.6% |
| Score decile 10 | 7394 | 23.4% | 6.7% | 7.3% |
| Score decile 1 | 7476 | 18.2% | 6.1% | 6.1% |
| Score top quintile ∩ buy state | 6039 | 21.7% | 5.9% | 5.9% |
| Score top decile ∩ buy state | 3161 | 23.3% | 7.2% | 6.8% |
| Financials lane top decile ∩ buy state | 460 | 12.4% | 0.7% | 3.7% |
| Current gates proxy | 9107 | 19.0% | 5.8% | 8.1% |
| Inflection (buy state + accelerating growth) | 10836 | 18.0% | 5.0% | 4.8% |
| Score top quintile ∩ buy state OR Inflection | 13443 | 18.2% | 4.8% | 4.9% |
| Buy state, any score (all tickers) | 33481 | 15.1% | 3.9% | 4.8% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +15.0% / 60% (n=3798)
- 2020–22: +7.2% / 51% (n=1711)
- 2023–26: +16.2% / 55% (n=1885)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 39734 | +0.7% / +0.2% | 51% | +2.0% / +0.7% | 52% | +9.1% / +2.5% | 53% | +0.1% | +1.3% |
| Caution | 21010 | +0.3% / +0.1% | 51% | +1.0% / +0.2% | 51% | +4.4% / -0.1% | 50% | -0.2% | -2.4% |
| Ignition | 12 | +2.0% / -0.8% | 50% | +11.9% / +0.3% | 50% | +27.7% / +4.6% | 55% | +0.8% | +21.5% |
| Pullback-buy | 287 | -0.2% / -1.1% | 46% | +0.9% / -0.0% | 50% | +6.2% / -1.3% | 49% | -0.5% | -0.1% |
| Breakout | 4458 | +0.5% / +0.1% | 51% | +1.9% / +0.5% | 51% | +8.8% / +1.8% | 53% | +0.1% | +2.7% |
| Confirmed trend | 31029 | +0.6% / +0.1% | 51% | +1.7% / +0.5% | 52% | +7.9% / +2.4% | 54% | +0.1% | +1.8% |
| Base | 31309 | +0.3% / +0.1% | 50% | +1.0% / +0.3% | 51% | +4.1% / +0.7% | 51% | -0.2% | -2.2% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 4215 | +1.1% | +2.9% | +12.5% | 57% |
| Caution | 2563 | +0.7% | +2.5% | +11.4% | 56% |
| Pullback-buy | 60 | +3.0% | +2.4% | +10.9% | 61% |
| Breakout | 819 | +0.9% | +1.8% | +11.5% | 54% |
| Confirmed trend | 5506 | +0.9% | +2.9% | +13.3% | 58% |
| Base | 3095 | +0.7% | +1.9% | +9.4% | 56% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2011-12-30 → 2026-11-30 (180 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +11.3% | +29.0% | 0.53 | -59.7% | 51% | 3 |
| Financials lane: top quintile ∩ Buy state | +14.7% | +22.0% | 0.74 | -44.3% | 58% | 6 |
| Score top decile | +26.4% | +18.3% | 1.38 | -28.7% | 67% | 44 |
| Score top quintile ∩ Buy state | +26.1% | +18.9% | 1.33 | -23.8% | 65% | 35 |
| Score top decile ∩ Buy state | +27.5% | +19.3% | 1.37 | -24.4% | 66% | 18 |
| Score top decile ∩ Confirmed trend | +27.9% | +19.7% | 1.36 | -24.8% | 66% | 16 |
| Buy state only (all tickers) | +19.8% | +14.2% | 1.36 | -22.9% | 67% | 198 |
| Inflection (buy state + accelerating growth) | +24.3% | +16.5% | 1.41 | -21.3% | 66% | 64 |
| Score top quintile ∩ Buy state OR Inflection | +23.8% | +16.2% | 1.41 | -20.3% | 66% | 79 |
| Current gates proxy (beat≥2Q, rev≥20%) | +28.0% | +17.9% | 1.48 | -19.3% | 68% | 57 |
| 12-1 momentum top decile (all) | +30.1% | +19.4% | 1.46 | -25.4% | 72% | 71 |
| Scored universe (equal weight) | +20.6% | +14.9% | 1.35 | -22.3% | 70% | 458 |
| All tickers (equal weight) | +19.1% | +14.8% | 1.26 | -25.9% | 68% | 706 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +25.6% | +19.2% | 1.29 | -26.2% | 62% | 18 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +26.2% | +19.7% | 1.29 | -27.0% | 62% | 16 |
| Score top decile + NDX storm-warning regime | +25.9% | +17.2% | 1.43 | -19.3% | 63% | 44 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +23.8% | +15.9% | 1.43 | -17.1% | 62% | 64 |
| Scored universe (equal weight) + NDX storm-warning regime | +20.5% | +13.3% | 1.48 | -18.0% | 66% | 458 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +26.1% | +19.2% | 1.31 | -24.4% | 62% | 18 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +26.6% | +19.7% | 1.31 | -24.8% | 62% | 16 |
| Score top decile + NDX storm-warning, all-or-nothing | +26.4% | +17.3% | 1.45 | -19.3% | 63% | 44 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +23.9% | +16.1% | 1.42 | -20.1% | 62% | 64 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +20.5% | +13.7% | 1.45 | -22.5% | 67% | 458 |
| S&P 500 | +12.4% | +13.9% | 0.91 | -24.8% | 66% |  |
| S&P 500 + NDX storm-warning regime | +12.3% | +12.5% | 0.99 | -19.1% | 63% |  |
| MSCI ACWI (ETF) | +10.9% | +13.6% | 0.83 | -25.7% | 66% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **1206** across 586 tickers (908 episodes in names with fundamentals). Median gain 181%, median length 604 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 1206 | 95% | **81%** | 48% | 49% |
| Technical buy state (any) | with fundamentals | 908 | 96% | **82%** | 49% | 49% |
| Score top quintile | with fundamentals | 908 | 55% | **45%** | 35% |  |
| Score top quintile ∩ buy state | with fundamentals | 908 | 48% | **35%** | 20% | 37% |
| Current gates proxy | with fundamentals | 908 | 43% | **29%** | 20% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 908 | 80% | **60%** | 33% | 40% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 908 | 85% | **65%** | 37% | 42% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=1168): median drawdown from peak when the state first turned Caution/Exit **-19%**; median worst drawdown in the 12 months after the peak -38%; episodes with no Caution/Exit within the sample: 3%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2011 | 1 | 0% | 100% | 100% | 100% |
| 2012 | 47 | 34% | 74% | 74% | 91% |
| 2013 | 54 | 48% | 46% | 61% | 93% |
| 2014 | 17 | 53% | 41% | 71% | 94% |
| 2015 | 14 | 57% | 79% | 79% | 93% |
| 2016 | 66 | 41% | 76% | 79% | 91% |
| 2017 | 26 | 50% | 65% | 69% | 88% |
| 2018 | 25 | 60% | 88% | 88% | 96% |
| 2019 | 51 | 57% | 69% | 76% | 88% |
| 2020 | 294 | 21% | 53% | 56% | 77% |
| 2021 | 7 | 14% | 29% | 29% | 29% |
| 2022 | 90 | 51% | 64% | 70% | 77% |
| 2023 | 84 | 42% | 74% | 79% | 92% |
| 2024 | 45 | 44% | 62% | 71% | 82% |
| 2025 | 74 | 16% | 49% | 51% | 78% |
| 2026 | 13 | 0% | 8% | 8% | 8% |

**The 25 largest episodes (names with fundamentals):**

| Ticker | Start | Peak | Gain | Score+state flag | Captured | Inflection flag | Captured | Union caught | Exit drawdown |
|---|---|---|---:|---|---:|---|---:|---|---:|
| SHOP.TO | 2016-01-13 | 2021-11-19 | +7789% | 2017-01-31 | 42% | 2016-07-29 | 63% | yes | -20% |
| SMCI | 2020-03-18 | 2024-03-13 | +7335% | 2022-08-31 | 24% | 2021-02-26 | 48% | yes | -34% |
| FIX | 2020-03-16 | 2026-06-22 | +6683% | 2021-01-29 | 56% | 2021-01-29 | 56% | yes | -25% |
| SNDK | 2025-02-13 | 2026-06-25 | +6386% | 2026-05-29 | 1% | 2026-01-30 | 5% | yes | -48% |
| 285A.T | 2024-12-18 | 2026-06-22 | +6359% | 2026-05-29 | 1% | 2026-02-27 | 6% | yes | -57% |
| VIPS | 2012-03-23 | 2015-04-10 | +5355% | 2013-03-29 | 17% | 2013-03-29 | 17% | yes | -26% |
| CGPOWER.NS | 2019-11-18 | 2024-10-11 | +4843% | 2023-05-31 | 2% | 2020-11-30 | 36% | yes | -17% |
| CLS.TO | 2022-08-26 | 2026-06-02 | +4284% | 2025-07-31 | 3% | 2024-04-30 | 23% | yes | -30% |
| GVT&D.NS | 2022-05-19 | 2026-06-19 | +4258% | 2024-12-31 | 3% | 2023-06-30 | 49% | yes | -25% |
| VRT | 2022-06-13 | 2026-05-14 | +3915% | 2023-10-31 | 22% | 2023-04-28 | 62% | yes | -36% |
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
| FTAI | 2022-06-13 | 2026-02-26 | +2252% | 2023-07-31 | 40% | 2023-01-31 | 61% | yes | -19% |
| CRS | 2022-07-01 | 2026-07-06 | +2249% | – |  | 2023-01-31 | 54% | yes | -37% |
| ATI | 2020-03-12 | 2026-08-17 | +2218% | – |  | 2020-12-31 | 58% | yes | -29% |
| PLTR | 2022-08-11 | 2025-11-03 | +2099% | 2023-05-31 | 62% | 2023-05-31 | 62% | yes | -29% |
| PWR | 2020-02-04 | 2026-05-06 | +1920% | – |  | 2020-10-30 | 61% | yes | -15% |
| TSLA | 2019-02-13 | 2021-11-04 | +1896% | 2020-10-30 | 11% | 2020-04-30 | 36% | yes | -24% |
| FUTU | 2019-06-19 | 2021-02-16 | +1808% | 2020-05-29 | 61% | 2020-05-29 | 61% | yes | -26% |
| LPLA | 2016-02-12 | 2022-11-08 | +1728% | 2018-07-31 | 19% | 2016-11-30 | 35% | yes | -20% |
| MDB | 2017-10-19 | 2021-11-16 | +1724% | 2019-05-31 | 18% | 2018-10-31 | 36% | yes | -31% |
| 6857.T | 2022-06-10 | 2026-10-06 | +1692% | 2023-02-28 | 75% | 2024-01-31 | 34% | yes | -33% |

## 7. Daily cadence — buy the day the confirmation prints (vs acting at month-ends)

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.


**Universe: core list + fintech add-on** (financials-lane names in the pooled growth top 5% with quality above the bottom quarter join the list; exclusions kept).

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +27.3% | -39.5% | 2026-11-25 | 1.25 | 1279 | 38% | +8.6% | -2.5% | 8% | 0% | 58 / 99 | 23.1 | 37 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +26.6% | -38.0% | 2026-11-25 | 1.25 | 1279 | 38% | +8.6% | -2.5% | 8% | 0% | 58 / 99 | 23.1 | 37 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.8% | -34.3% | 2026-11-23 | 1.26 | 1137 | 39% | +9.1% | -2.1% | 8% | 0% | 77 / 106 | 22.1 | 37 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.4% | -32.7% | 2026-11-20 | 1.27 | 778 | 44% | +12.8% | -2.2% | 12% | 1% | 103 / 144 | 20.5 | 37 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.7% | -30.3% | 2026-11-20 | 1.29 | 778 | 44% | +12.8% | -2.2% | 12% | 1% | 103 / 144 | 20.5 | 37 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.4% | -29.1% | 2023-05-02 | 1.21 | 709 | 44% | +11.0% | -2.9% | 11% | 0% | 100 / 143 | 18.5 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +29.4% | -29.6% | 2026-11-20 | 1.29 | 637 | 48% | +16.2% | -0.8% | 14% | 2% | 128 / 175 | 20.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.9% | -27.4% | 2025-04-07 | 1.32 | 637 | 48% | +16.2% | -0.8% | 14% | 2% | 128 / 175 | 20.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +28.7% | -29.3% | 2025-04-07 | 1.31 | 637 | 49% | +16.1% | -0.6% | 13% | 2% | 128 / 175 | 20.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +27.3% | -27.8% | 2026-11-23 | 1.27 | 605 | 46% | +13.6% | -1.8% | 12% | 1% | 118 / 165 | 18.3 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +28.1% | -27.1% | 2025-04-07 | 1.36 | 779 | 49% | +15.6% | -1.1% | 13% | 2% | 132 / 177 | 25.2 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +27.9% | -26.2% | 2025-04-07 | 1.37 | 800 | 49% | +15.5% | -0.8% | 13% | 2% | 132 / 177 | 25.9 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +27.6% | -24.3% | 2023-03-13 | 1.40 | 619 | 51% | +31.3% | +0.3% | 20% | 4% | 190 / 328 | 37.1 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +28.3% | -26.5% | 2023-02-22 | 1.36 | 590 | 49% | +24.2% | -0.3% | 18% | 4% | 166 / 281 | 30.3 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +29.1% | -31.7% | 2026-11-20 | 1.32 | 638 | 49% | +18.8% | -0.3% | 15% | 2% | 143 / 203 | 23.7 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +28.3% | -30.0% | 2026-11-20 | 1.31 | 644 | 49% | +18.5% | -0.7% | 15% | 2% | 140 / 198 | 23.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +29.6% | -29.7% | 2026-11-20 | 1.35 | 646 | 50% | +21.0% | -0.1% | 15% | 2% | 140 / 200 | 23.6 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.9% | -27.1% | 2023-05-02 | 1.31 | 637 | 48% | +16.2% | -0.8% | 14% | 2% | 128 / 175 | 20.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +22.7% | -35.1% | 2019-10-08 | 1.20 | 637 | 48% | +16.2% | -0.8% | 14% | 2% | 128 / 175 | 20.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +26.6% | -28.4% | 2018-12-24 | 1.29 | 637 | 48% | +16.2% | -0.8% | 14% | 2% | 128 / 175 | 20.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +29.4% | -35.8% | 2022-06-13 | 1.24 | 637 | 48% | +16.2% | -0.8% | 14% | 2% | 128 / 175 | 20.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +23.9% | -27.5% | 2026-11-20 | 1.22 | 663 | 49% | +10.8% | -0.2% | 10% | 2% | 95 / 143 | 17.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +27.0% | -26.4% | 2023-05-02 | 1.29 | 652 | 48% | +13.7% | -1.3% | 13% | 2% | 113 / 165 | 19.7 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +28.8% | -27.5% | 2026-11-20 | 1.30 | 541 | 45% | +14.9% | -2.3% | 12% | 1% | 112 / 166 | 16.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +27.1% | -26.2% | 2023-02-21 | 1.29 | 617 | 48% | +15.1% | -1.2% | 13% | 2% | 127 / 175 | 19.7 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +29.7% | -26.5% | 2023-05-02 | 1.38 | 572 | 49% | +17.1% | -0.8% | 14% | 1% | 132 / 178 | 18.6 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +28.0% | -28.0% | 2023-05-02 | 1.32 | 519 | 48% | +16.1% | -1.3% | 14% | 2% | 130 / 177 | 16.8 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +29.6% | -27.7% | 2023-05-02 | 1.38 | 475 | 49% | +18.0% | -1.3% | 14% | 1% | 128 / 179 | 15.5 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +33.8% | -27.7% | 2025-04-07 | 1.51 | 827 | 50% | +19.3% | +0.0% | 14% | 1% | 126 / 170 | 25.7 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +34.0% | -29.2% | 2025-04-07 | 1.51 | 827 | 51% | +18.9% | +0.5% | 14% | 1% | 126 / 170 | 25.7 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +23.3% | -27.6% | 2023-05-02 | 1.22 | 637 | 48% | +16.2% | -0.8% | 14% | 2% | 128 / 175 | 20.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +25.1% | -26.7% | 2023-05-02 | 1.26 | 637 | 48% | +16.2% | -0.8% | 14% | 2% | 128 / 175 | 20.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +23.0% | -28.6% | 2023-05-02 | 1.20 | 637 | 48% | +16.2% | -0.8% | 14% | 2% | 128 / 175 | 20.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +24.5% | -24.2% | 2023-05-02 | 1.25 | 637 | 48% | +16.2% | -0.8% | 14% | 2% | 128 / 175 | 20.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +36.1% | -34.3% | 2023-05-02 | 1.40 | 637 | 48% | +16.2% | -0.8% | 14% | 2% | 128 / 175 | 20.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +30.3% | -28.9% | 2023-05-02 | 1.32 | 637 | 48% | +16.2% | -0.8% | 14% | 2% | 128 / 175 | 20.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +29.9% | -29.4% | 2023-05-02 | 1.32 | 637 | 48% | +16.2% | -0.8% | 14% | 2% | 128 / 175 | 20.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +28.0% | -27.6% | 2020-04-01 | 1.31 | 726 | 47% | +15.5% | -1.6% | 13% | 2% | 116 / 165 | 21.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +29.0% | -28.8% | 2020-04-03 | 1.33 | 726 | 47% | +15.5% | -1.6% | 13% | 2% | 116 / 165 | 21.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +32.2% | -32.2% | 2020-04-01 | 1.38 | 726 | 47% | +15.5% | -1.6% | 13% | 2% | 116 / 165 | 21.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +29.9% | -30.0% | 2020-04-03 | 1.34 | 726 | 47% | +15.5% | -1.6% | 13% | 2% | 116 / 165 | 21.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +33.1% | -33.4% | 2020-04-03 | 1.39 | 726 | 47% | +15.5% | -1.6% | 13% | 2% | 116 / 165 | 21.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +32.9% | -33.5% | 2020-04-03 | 1.38 | 726 | 47% | +15.5% | -1.6% | 13% | 2% | 116 / 165 | 21.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +28.8% | -29.1% | 2020-04-03 | 1.31 | 742 | 48% | +15.3% | -1.4% | 12% | 2% | 106 / 156 | 21.0 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +31.9% | -32.5% | 2020-04-01 | 1.37 | 742 | 48% | +15.3% | -1.4% | 12% | 2% | 106 / 156 | 21.0 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +32.4% | -33.6% | 2020-04-03 | 1.36 | 742 | 48% | +15.3% | -1.4% | 12% | 2% | 106 / 156 | 21.0 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +32.6% | -33.8% | 2020-04-03 | 1.37 | 742 | 48% | +15.3% | -1.4% | 12% | 2% | 106 / 156 | 21.0 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +29.1% | -27.4% | 2025-04-07 | 1.30 | 655 | 47% | +15.8% | -1.3% | 13% | 2% | 129 / 175 | 20.7 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +35.6% | -27.4% | 2025-04-07 | 1.43 | 655 | 47% | +15.8% | -1.3% | 13% | 2% | 129 / 175 | 20.7 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +35.5% | -27.4% | 2025-04-07 | 1.45 | 637 | 48% | +16.2% | -0.8% | 14% | 2% | 128 / 175 | 20.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +29.5% | -34.3% | 2023-05-02 | 1.27 | 637 | 48% | +16.2% | -0.8% | 14% | 2% | 128 / 175 | 20.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +31.1% | -34.3% | 2023-05-02 | 1.32 | 637 | 48% | +16.2% | -0.8% | 14% | 2% | 128 / 175 | 20.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +28.4% | -32.1% | 2023-02-21 | 1.29 | 637 | 48% | +16.2% | -0.8% | 14% | 2% | 128 / 175 | 20.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +29.5% | -34.3% | 2023-05-02 | 1.27 | 637 | 48% | +16.2% | -0.8% | 14% | 2% | 128 / 175 | 20.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +30.9% | -34.3% | 2023-05-02 | 1.31 | 637 | 48% | +16.2% | -0.8% | 14% | 2% | 128 / 175 | 20.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +30.3% | -28.5% | 2023-05-02 | 1.32 | 637 | 48% | +16.2% | -0.8% | 14% | 2% | 128 / 175 | 20.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +36.9% | -28.5% | 2023-05-02 | 1.45 | 637 | 48% | +16.2% | -0.8% | 14% | 2% | 128 / 175 | 20.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +38.6% | -28.5% | 2023-05-02 | 1.49 | 637 | 48% | +16.2% | -0.8% | 14% | 2% | 128 / 175 | 20.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +35.6% | -27.4% | 2025-04-07 | 1.45 | 637 | 48% | +16.2% | -0.8% | 14% | 2% | 128 / 175 | 20.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +36.9% | -28.5% | 2023-05-02 | 1.45 | 637 | 48% | +16.2% | -0.8% | 14% | 2% | 128 / 175 | 20.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +38.4% | -28.5% | 2023-05-02 | 1.49 | 637 | 48% | +16.2% | -0.8% | 14% | 2% | 128 / 175 | 20.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +32.2% | -27.4% | 2025-04-07 | 1.38 | 637 | 48% | +16.2% | -0.8% | 14% | 2% | 128 / 175 | 20.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +35.1% | -28.0% | 2023-05-02 | 1.43 | 637 | 48% | +16.2% | -0.8% | 14% | 2% | 128 / 175 | 20.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +36.8% | -28.4% | 2023-05-02 | 1.46 | 637 | 48% | +16.2% | -0.8% | 14% | 2% | 128 / 175 | 20.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +38.0% | -28.3% | 2023-05-02 | 1.48 | 637 | 48% | +16.2% | -0.8% | 14% | 2% | 128 / 175 | 20.4 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm, 2x in V windows | +40.5% | -27.7% | 2025-04-07 | 1.63 | 827 | 50% | +19.3% | +0.0% | 14% | 1% | 126 / 170 | 25.7 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +43.1% | -27.7% | 2025-04-07 | 1.65 | 827 | 50% | +19.3% | +0.0% | 14% | 1% | 126 / 170 | 25.7 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed [executed one close later] | +42.7% | -29.2% | 2025-04-07 | 1.64 | 827 | 51% | +18.9% | +0.5% | 14% | 1% | 126 / 170 | 25.7 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm, 2x in V windows | +40.3% | -28.9% | 2025-04-07 | 1.61 | 820 | 50% | +20.9% | -0.2% | 15% | 1% | 129 / 175 | 26.2 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +43.0% | -28.9% | 2025-04-07 | 1.63 | 820 | 50% | +20.9% | -0.2% | 15% | 1% | 129 / 175 | 26.2 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm, 2x in V windows | +40.6% | -28.6% | 2026-11-20 | 1.60 | 792 | 50% | +21.3% | -0.2% | 16% | 1% | 139 / 184 | 26.6 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +43.2% | -28.6% | 2026-11-20 | 1.62 | 792 | 50% | +21.3% | -0.2% | 16% | 1% | 139 / 184 | 26.6 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm, 2x in V windows | +38.6% | -30.6% | 2026-11-20 | 1.54 | 822 | 49% | +20.8% | -0.7% | 15% | 1% | 134 / 181 | 27.2 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +41.3% | -30.6% | 2026-11-20 | 1.57 | 822 | 49% | +20.8% | -0.7% | 15% | 1% | 134 / 181 | 27.2 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +37.9% | -27.7% | 2025-04-07 | 1.57 | 827 | 50% | +19.3% | +0.0% | 14% | 1% | 126 / 170 | 25.7 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book [executed one close later] | +37.8% | -29.2% | 2025-04-07 | 1.57 | 827 | 51% | +18.9% | +0.5% | 14% | 1% | 126 / 170 | 25.7 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +41.0% | -27.7% | 2025-04-07 | 1.62 | 827 | 50% | +19.3% | +0.0% | 14% | 1% | 126 / 170 | 25.7 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book [executed one close later] | +40.7% | -29.2% | 2025-04-07 | 1.61 | 827 | 51% | +18.9% | +0.5% | 14% | 1% | 126 / 170 | 25.7 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +42.3% | -27.7% | 2025-04-07 | 1.64 | 827 | 50% | +19.3% | +0.0% | 14% | 1% | 126 / 170 | 25.7 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book [executed one close later] | +42.1% | -29.2% | 2025-04-07 | 1.63 | 827 | 51% | +18.9% | +0.5% | 14% | 1% | 126 / 170 | 25.7 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +42.9% | -27.7% | 2025-04-07 | 1.65 | 827 | 50% | +19.3% | +0.0% | 14% | 1% | 126 / 170 | 25.7 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +42.8% | -29.2% | 2025-04-07 | 1.65 | 827 | 51% | +18.9% | +0.5% | 14% | 1% | 126 / 170 | 25.7 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +29.0% | -32.3% | 2026-11-20 | 1.30 | 736 | 49% | +16.4% | -0.8% | 13% | 2% | 136 / 180 | 24.2 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.2% | -29.0% | 2026-11-20 | 1.33 | 736 | 49% | +16.4% | -0.8% | 13% | 2% | 136 / 180 | 24.2 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +27.6% | -30.4% | 2026-11-23 | 1.31 | 743 | 48% | +14.6% | -1.3% | 12% | 1% | 121 / 168 | 22.7 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +28.3% | -37.4% | 2022-06-13 | 1.24 | 736 | 49% | +16.4% | -0.8% | 13% | 2% | 136 / 180 | 24.2 | 37 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +36.5% | -29.0% | 2026-11-20 | 1.48 | 736 | 49% | +16.4% | -0.8% | 13% | 2% | 136 / 180 | 24.2 | 37 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +28.4% | -38.7% | 2026-11-23 | 1.22 | 603 | 46% | +13.8% | -2.0% | 12% | 1% | 123 / 163 | 18.0 | 37 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +27.8% | -36.7% | 2026-11-23 | 1.23 | 603 | 46% | +13.8% | -2.0% | 12% | 1% | 123 / 163 | 18.0 | 37 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +28.2% | -35.4% | 2026-11-23 | 1.25 | 573 | 48% | +13.4% | -0.9% | 13% | 1% | 120 / 161 | 16.8 | 37 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +30.1% | -31.7% | 2026-11-20 | 1.32 | 643 | 50% | +19.9% | +0.0% | 15% | 2% | 153 / 204 | 23.9 | 37 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +29.0% | -29.4% | 2026-11-20 | 1.33 | 643 | 50% | +19.9% | +0.0% | 15% | 2% | 153 / 204 | 23.9 | 37 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +29.4% | -29.8% | 2025-04-07 | 1.32 | 656 | 49% | +18.1% | -0.1% | 14% | 1% | 137 / 188 | 22.5 | 37 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.8% | -27.3% | 2018-12-24 | 1.31 | 643 | 50% | +19.9% | +0.0% | 15% | 2% | 153 / 204 | 23.9 | 37 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.5% | -34.0% | 2019-10-02 | 1.20 | 643 | 50% | +19.9% | +0.0% | 15% | 2% | 153 / 204 | 23.9 | 37 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +26.1% | -28.4% | 2018-12-24 | 1.28 | 643 | 50% | +19.9% | +0.0% | 15% | 2% | 153 / 204 | 23.9 | 37 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +29.1% | -35.0% | 2022-06-13 | 1.24 | 643 | 50% | +19.9% | +0.0% | 15% | 2% | 153 / 204 | 23.9 | 37 |
| Db10.U75.Dn30 | daily | Caution/Exit | drift | storm | +27.4% | -38.2% | 2026-11-25 | 1.15 | 894 | 36% | +7.2% | -2.8% | 7% | 0% | 54 / 94 | 15.3 | 25 |
| Db10.U75.Dn30 | daily | Caution/Exit | monthly EW | storm | +26.8% | -36.4% | 2026-11-25 | 1.16 | 894 | 36% | +7.2% | -2.8% | 7% | 0% | 54 / 94 | 15.3 | 25 |
| Db10.U75.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -33.2% | 2026-11-25 | 1.13 | 790 | 38% | +7.5% | -2.4% | 7% | 0% | 75 / 101 | 14.6 | 25 |
| Db10.U75.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.7% | -42.7% | 2020-03-12 | 1.10 | 524 | 42% | +11.0% | -2.8% | 11% | 0% | 100 / 141 | 13.5 | 25 |
| Db10.U75.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.2% | -43.2% | 2020-03-12 | 1.11 | 524 | 42% | +11.0% | -2.8% | 11% | 0% | 100 / 141 | 13.5 | 25 |
| Db10.U75.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.3% | -43.1% | 2020-04-09 | 1.00 | 467 | 41% | +9.4% | -3.3% | 10% | 0% | 99 / 140 | 11.9 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +26.0% | -42.7% | 2020-03-12 | 1.07 | 436 | 48% | +13.5% | -1.0% | 13% | 1% | 124 / 169 | 13.5 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.0% | -43.2% | 2020-03-12 | 1.10 | 436 | 48% | +13.5% | -1.0% | 13% | 1% | 124 / 169 | 13.5 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +26.3% | -38.2% | 2020-03-12 | 1.11 | 436 | 48% | +13.5% | -1.7% | 12% | 1% | 124 / 169 | 13.5 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.3% | -39.1% | 2020-04-09 | 1.02 | 406 | 45% | +11.1% | -2.5% | 11% | 0% | 116 / 157 | 11.7 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.6% | -40.1% | 2020-03-12 | 1.06 | 436 | 48% | +13.5% | -1.0% | 13% | 1% | 124 / 169 | 13.5 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.0% | -47.2% | 2020-03-05 | 0.94 | 436 | 48% | +13.5% | -1.0% | 13% | 1% | 124 / 169 | 13.5 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.2% | -44.1% | 2020-03-20 | 1.06 | 436 | 48% | +13.5% | -1.0% | 13% | 1% | 124 / 169 | 13.5 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +26.7% | -50.8% | 2020-03-20 | 1.06 | 436 | 48% | +13.5% | -1.0% | 13% | 1% | 124 / 169 | 13.5 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +32.4% | -29.0% | 2020-03-12 | 1.35 | 613 | 50% | +18.2% | -0.1% | 14% | 0% | 119 / 162 | 18.2 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +32.9% | -27.3% | 2026-11-20 | 1.36 | 613 | 49% | +17.8% | -0.3% | 14% | 0% | 119 / 162 | 18.2 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +40.8% | -29.0% | 2020-03-12 | 1.47 | 613 | 50% | +18.2% | -0.1% | 14% | 0% | 119 / 162 | 18.2 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +40.4% | -27.3% | 2026-11-20 | 1.46 | 613 | 49% | +17.8% | -0.3% | 14% | 0% | 119 / 162 | 18.2 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.6% | -29.6% | 2020-03-12 | 1.19 | 521 | 48% | +14.1% | -1.3% | 13% | 1% | 132 / 174 | 16.5 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.5% | -29.8% | 2020-03-12 | 1.19 | 521 | 48% | +14.1% | -1.3% | 13% | 1% | 132 / 174 | 16.5 | 25 |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +24.9% | -29.1% | 2025-04-07 | 1.12 | 530 | 46% | +11.5% | -1.8% | 11% | 1% | 119 / 158 | 15.3 | 25 |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.8% | -35.1% | 2026-11-23 | 1.06 | 401 | 47% | +11.7% | -2.1% | 10% | 1% | 125 / 157 | 11.6 | 25 |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.7% | -34.4% | 2020-04-09 | 1.06 | 401 | 47% | +11.7% | -2.1% | 10% | 1% | 125 / 157 | 11.6 | 25 |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -35.7% | 2016-05-06 | 0.99 | 378 | 48% | +10.6% | -1.0% | 10% | 1% | 122 / 153 | 10.7 | 25 |
| Db10.U75.Dn30 | month-end | Caution/Exit | drift | storm | +29.4% | -30.8% | 2026-11-20 | 1.20 | 451 | 50% | +17.1% | +0.0% | 14% | 1% | 153 / 198 | 16.3 | 25 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | storm | +28.1% | -28.6% | 2026-11-20 | 1.20 | 451 | 50% | +17.1% | +0.0% | 14% | 1% | 153 / 198 | 16.3 | 25 |
| Db10.U75.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +26.3% | -29.3% | 2025-04-07 | 1.13 | 458 | 48% | +14.4% | -0.5% | 13% | 1% | 150 / 179 | 15.0 | 25 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.7% | -27.5% | 2018-12-24 | 1.16 | 451 | 50% | +17.1% | +0.0% | 14% | 1% | 153 / 198 | 16.3 | 25 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.0% | -32.7% | 2019-03-06 | 1.04 | 451 | 50% | +17.1% | +0.0% | 14% | 1% | 153 / 198 | 16.3 | 25 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +25.5% | -28.5% | 2018-12-24 | 1.16 | 451 | 50% | +17.1% | +0.0% | 14% | 1% | 153 / 198 | 16.3 | 25 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | none | +29.4% | -34.5% | 2020-03-18 | 1.16 | 451 | 50% | +17.1% | +0.0% | 14% | 1% | 153 / 198 | 16.3 | 25 |
| Ab10.U75.An30 | daily | Caution/Exit | drift | storm | +28.8% | -38.2% | 2026-11-25 | 1.21 | 901 | 36% | +7.6% | -2.8% | 7% | 0% | 57 / 94 | 15.4 | 25 |
| Ab10.U75.An30 | daily | Caution/Exit | monthly EW | storm | +27.9% | -36.3% | 2026-11-25 | 1.21 | 901 | 36% | +7.6% | -2.8% | 7% | 0% | 57 / 94 | 15.4 | 25 |
| Ab10.U75.An30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +27.2% | -33.4% | 2026-11-25 | 1.19 | 795 | 38% | +8.0% | -2.4% | 7% | 0% | 74 / 100 | 14.6 | 25 |
| Ab10.U75.An30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.6% | -34.0% | 2020-03-12 | 1.18 | 528 | 42% | +11.8% | -2.9% | 12% | 0% | 99 / 139 | 13.4 | 25 |
| Ab10.U75.An30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.4% | -33.4% | 2020-03-12 | 1.21 | 528 | 42% | +11.8% | -2.9% | 12% | 0% | 99 / 139 | 13.4 | 25 |
| Ab10.U75.An30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.7% | -35.0% | 2020-04-09 | 1.06 | 466 | 41% | +10.3% | -3.4% | 11% | 0% | 98 / 138 | 11.8 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +29.8% | -34.6% | 2020-03-12 | 1.20 | 438 | 48% | +15.9% | -0.8% | 14% | 1% | 122 / 168 | 13.5 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +29.3% | -34.1% | 2020-03-12 | 1.23 | 438 | 48% | +15.9% | -0.8% | 14% | 1% | 122 / 168 | 13.5 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +29.0% | -31.8% | 2020-03-12 | 1.22 | 438 | 48% | +15.9% | -1.5% | 13% | 1% | 122 / 168 | 13.5 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.0% | -32.5% | 2020-04-09 | 1.08 | 402 | 45% | +12.6% | -2.2% | 12% | 0% | 112 / 158 | 11.6 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.9% | -30.8% | 2020-03-12 | 1.20 | 438 | 48% | +15.9% | -0.8% | 14% | 1% | 122 / 168 | 13.5 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +22.3% | -38.6% | 2020-05-28 | 1.09 | 438 | 48% | +15.9% | -0.8% | 14% | 1% | 122 / 168 | 13.5 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +26.2% | -35.3% | 2020-03-20 | 1.18 | 438 | 48% | +15.9% | -0.8% | 14% | 1% | 122 / 168 | 13.5 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +29.9% | -42.7% | 2020-03-20 | 1.17 | 438 | 48% | +15.9% | -0.8% | 14% | 1% | 122 / 168 | 13.5 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +34.6% | -25.8% | 2025-04-07 | 1.44 | 629 | 51% | +19.7% | +0.4% | 15% | 0% | 118 / 162 | 18.6 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +34.5% | -26.9% | 2025-04-07 | 1.43 | 629 | 50% | +19.2% | +0.0% | 15% | 0% | 118 / 162 | 18.6 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +43.2% | -25.8% | 2025-04-07 | 1.55 | 629 | 51% | +19.7% | +0.4% | 15% | 0% | 118 / 162 | 18.6 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +42.3% | -26.9% | 2025-04-07 | 1.53 | 629 | 50% | +19.2% | +0.0% | 15% | 0% | 118 / 162 | 18.6 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +30.4% | -27.5% | 2018-12-24 | 1.25 | 519 | 48% | +15.5% | -1.4% | 13% | 1% | 132 / 172 | 16.3 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +29.4% | -27.3% | 2018-12-24 | 1.27 | 519 | 48% | +15.5% | -1.4% | 13% | 1% | 132 / 172 | 16.3 | 25 |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.7% | -29.5% | 2018-12-24 | 1.19 | 521 | 46% | +13.0% | -1.8% | 12% | 0% | 119 / 158 | 15.1 | 25 |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.7% | -34.4% | 2026-11-23 | 1.11 | 415 | 46% | +11.7% | -2.9% | 10% | 1% | 118 / 155 | 11.8 | 25 |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.8% | -31.6% | 2026-11-23 | 1.11 | 415 | 46% | +11.7% | -2.9% | 10% | 1% | 118 / 155 | 11.8 | 25 |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.7% | -32.0% | 2019-01-14 | 1.08 | 389 | 48% | +11.3% | -2.3% | 11% | 1% | 118 / 152 | 10.9 | 25 |
| Ab10.U75.An30 | month-end | Caution/Exit | drift | storm | +30.5% | -30.0% | 2026-11-20 | 1.24 | 451 | 49% | +18.6% | -0.6% | 14% | 1% | 153 / 195 | 16.1 | 25 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | storm | +29.1% | -27.7% | 2026-11-20 | 1.24 | 451 | 49% | +18.6% | -0.6% | 14% | 1% | 153 / 195 | 16.1 | 25 |
| Ab10.U75.An30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.5% | -28.5% | 2018-12-24 | 1.17 | 455 | 47% | +15.4% | -0.7% | 13% | 1% | 149 / 178 | 14.7 | 25 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.8% | -27.8% | 2018-12-24 | 1.22 | 451 | 49% | +18.6% | -0.6% | 14% | 1% | 153 / 195 | 16.1 | 25 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.4% | -33.0% | 2019-03-06 | 1.11 | 451 | 49% | +18.6% | -0.6% | 14% | 1% | 153 / 195 | 16.1 | 25 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | trend half | +26.5% | -28.8% | 2018-12-24 | 1.21 | 451 | 49% | +18.6% | -0.6% | 14% | 1% | 153 / 195 | 16.1 | 25 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | none | +30.1% | -32.0% | 2022-06-13 | 1.19 | 451 | 49% | +18.6% | -0.6% | 14% | 1% | 153 / 195 | 16.1 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily | Caution/Exit | drift | storm | +27.7% | -41.3% | 2026-11-25 | 1.13 | 869 | 36% | +7.5% | -2.8% | 7% | 0% | 56 / 95 | 15.1 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +27.2% | -40.2% | 2026-11-25 | 1.14 | 869 | 36% | +7.5% | -2.8% | 7% | 0% | 56 / 95 | 15.1 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.1% | -36.7% | 2026-11-25 | 1.11 | 764 | 39% | +7.8% | -2.5% | 7% | 0% | 75 / 102 | 14.3 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.6% | -41.7% | 2020-03-12 | 1.10 | 514 | 43% | +11.7% | -2.8% | 12% | 1% | 101 / 143 | 13.4 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.2% | -42.1% | 2020-03-12 | 1.12 | 514 | 43% | +11.7% | -2.8% | 12% | 1% | 101 / 143 | 13.4 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -41.7% | 2020-04-09 | 1.02 | 455 | 42% | +9.9% | -3.3% | 11% | 0% | 99 / 141 | 11.8 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.1% | -42.7% | 2020-03-12 | 1.08 | 428 | 48% | +14.4% | -0.7% | 14% | 1% | 126 / 172 | 13.5 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.2% | -43.2% | 2020-03-12 | 1.12 | 428 | 48% | +14.4% | -0.7% | 14% | 1% | 126 / 172 | 13.5 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +27.5% | -38.2% | 2020-03-12 | 1.13 | 428 | 48% | +14.4% | -1.1% | 13% | 1% | 126 / 172 | 13.5 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.0% | -39.1% | 2020-04-09 | 1.05 | 396 | 45% | +11.8% | -2.1% | 12% | 0% | 117 / 160 | 11.6 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.7% | -40.1% | 2020-03-12 | 1.07 | 428 | 48% | +14.4% | -0.7% | 14% | 1% | 126 / 172 | 13.5 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.0% | -47.2% | 2020-03-05 | 0.96 | 428 | 48% | +14.4% | -0.7% | 14% | 1% | 126 / 172 | 13.5 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +24.6% | -44.1% | 2020-03-20 | 1.08 | 428 | 48% | +14.4% | -0.7% | 14% | 1% | 126 / 172 | 13.5 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +28.6% | -50.8% | 2020-03-20 | 1.09 | 428 | 48% | +14.4% | -0.7% | 14% | 1% | 126 / 172 | 13.5 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +33.1% | -29.5% | 2025-04-07 | 1.35 | 601 | 50% | +18.8% | +0.0% | 15% | 1% | 120 / 164 | 18.0 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +33.5% | -29.6% | 2025-04-07 | 1.36 | 601 | 50% | +18.3% | -0.2% | 14% | 1% | 120 / 164 | 18.0 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +41.6% | -29.8% | 2023-10-27 | 1.46 | 601 | 50% | +18.8% | +0.0% | 15% | 1% | 120 / 164 | 18.0 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +41.0% | -31.4% | 2023-10-27 | 1.45 | 601 | 50% | +18.3% | -0.2% | 14% | 1% | 120 / 164 | 18.0 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +29.1% | -31.6% | 2020-03-12 | 1.17 | 506 | 49% | +14.9% | -0.7% | 13% | 1% | 134 / 176 | 16.3 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.1% | -32.0% | 2020-03-12 | 1.19 | 506 | 49% | +14.9% | -0.7% | 13% | 1% | 134 / 176 | 16.3 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.9% | -32.5% | 2025-04-08 | 1.13 | 515 | 46% | +11.9% | -1.7% | 11% | 0% | 119 / 159 | 15.0 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.2% | -37.3% | 2020-04-09 | 1.05 | 391 | 48% | +12.2% | -1.4% | 10% | 1% | 126 / 159 | 11.5 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.1% | -37.2% | 2020-04-09 | 1.05 | 391 | 48% | +12.2% | -1.4% | 10% | 1% | 126 / 159 | 11.5 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.9% | -35.7% | 2016-05-06 | 0.98 | 369 | 49% | +10.8% | -0.5% | 10% | 1% | 119 / 154 | 10.4 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | drift | storm | +29.8% | -31.5% | 2025-04-07 | 1.19 | 443 | 51% | +18.0% | +0.4% | 15% | 1% | 153 / 201 | 16.3 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +28.6% | -28.9% | 2025-04-07 | 1.19 | 443 | 51% | +18.0% | +0.4% | 15% | 1% | 153 / 201 | 16.3 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.7% | -30.4% | 2025-04-07 | 1.14 | 450 | 49% | +15.2% | +0.0% | 14% | 1% | 150 / 181 | 14.9 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.2% | -27.5% | 2018-12-24 | 1.15 | 443 | 51% | +18.0% | +0.4% | 15% | 1% | 153 / 201 | 16.3 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.6% | -32.7% | 2019-03-06 | 1.04 | 443 | 51% | +18.0% | +0.4% | 15% | 1% | 153 / 201 | 16.3 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +26.2% | -28.5% | 2018-12-24 | 1.15 | 443 | 51% | +18.0% | +0.4% | 15% | 1% | 153 / 201 | 16.3 | 25 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +30.4% | -35.1% | 2020-03-18 | 1.15 | 443 | 51% | +18.0% | +0.4% | 15% | 1% | 153 / 201 | 16.3 | 25 |
| Db10x3.Q100x33.U75x50.Dn30 | daily | Caution/Exit | drift | storm | +27.7% | -41.3% | 2026-11-25 | 1.13 | 870 | 36% | +7.5% | -2.8% | 7% | 0% | 56 / 95 | 15.1 | 25 |
| Db10x3.Q100x33.U75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +27.2% | -40.2% | 2026-11-25 | 1.14 | 870 | 36% | +7.5% | -2.8% | 7% | 0% | 56 / 95 | 15.1 | 25 |
| Db10x3.Q100x33.U75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.1% | -36.7% | 2026-11-25 | 1.11 | 765 | 39% | +7.8% | -2.5% | 7% | 0% | 75 / 102 | 14.3 | 25 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.6% | -41.7% | 2020-03-12 | 1.10 | 514 | 43% | +11.8% | -2.8% | 12% | 1% | 101 / 143 | 13.4 | 25 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.2% | -42.1% | 2020-03-12 | 1.12 | 514 | 43% | +11.8% | -2.8% | 12% | 1% | 101 / 143 | 13.4 | 25 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.6% | -41.7% | 2020-04-09 | 1.02 | 455 | 42% | +10.0% | -3.3% | 11% | 0% | 99 / 142 | 11.8 | 25 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.2% | -42.7% | 2020-03-12 | 1.08 | 428 | 48% | +14.3% | -0.7% | 13% | 1% | 126 / 171 | 13.4 | 25 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.3% | -43.2% | 2020-03-12 | 1.12 | 428 | 48% | +14.3% | -0.7% | 13% | 1% | 126 / 171 | 13.4 | 25 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +27.5% | -38.2% | 2020-03-12 | 1.13 | 428 | 48% | +14.3% | -1.1% | 13% | 1% | 126 / 171 | 13.4 | 25 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.1% | -39.1% | 2020-04-09 | 1.05 | 396 | 45% | +11.7% | -2.1% | 12% | 0% | 117 / 159 | 11.5 | 25 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.8% | -40.1% | 2020-03-12 | 1.07 | 428 | 48% | +14.3% | -0.7% | 13% | 1% | 126 / 171 | 13.4 | 25 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.0% | -47.2% | 2020-03-05 | 0.95 | 428 | 48% | +14.3% | -0.7% | 13% | 1% | 126 / 171 | 13.4 | 25 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +24.7% | -44.1% | 2020-03-20 | 1.08 | 428 | 48% | +14.3% | -0.7% | 13% | 1% | 126 / 171 | 13.4 | 25 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +28.7% | -50.8% | 2020-03-20 | 1.09 | 428 | 48% | +14.3% | -0.7% | 13% | 1% | 126 / 171 | 13.4 | 25 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +33.1% | -29.3% | 2025-04-07 | 1.35 | 601 | 50% | +18.7% | +0.0% | 14% | 1% | 120 / 163 | 18.0 | 25 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +33.6% | -29.6% | 2025-04-07 | 1.36 | 601 | 50% | +18.2% | -0.2% | 14% | 1% | 120 / 163 | 18.0 | 25 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +41.7% | -29.6% | 2023-10-27 | 1.46 | 601 | 50% | +18.7% | +0.0% | 14% | 1% | 120 / 163 | 18.0 | 25 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +41.1% | -31.1% | 2023-10-27 | 1.45 | 601 | 50% | +18.2% | -0.2% | 14% | 1% | 120 / 163 | 18.0 | 25 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +29.1% | -31.6% | 2020-03-12 | 1.17 | 506 | 49% | +14.8% | -0.7% | 13% | 1% | 134 / 175 | 16.2 | 25 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.2% | -32.0% | 2020-03-12 | 1.19 | 506 | 49% | +14.8% | -0.7% | 13% | 1% | 134 / 175 | 16.2 | 25 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.0% | -32.4% | 2025-04-08 | 1.13 | 515 | 46% | +11.9% | -1.7% | 11% | 0% | 119 / 159 | 14.9 | 25 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.2% | -37.3% | 2020-04-09 | 1.05 | 392 | 48% | +12.3% | -1.2% | 10% | 1% | 126 / 160 | 11.5 | 25 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.2% | -37.2% | 2020-04-09 | 1.05 | 392 | 48% | +12.3% | -1.2% | 10% | 1% | 126 / 160 | 11.5 | 25 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.0% | -35.7% | 2016-05-06 | 0.98 | 370 | 49% | +10.8% | -0.5% | 10% | 1% | 122 / 154 | 10.5 | 25 |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | Caution/Exit | drift | storm | +29.9% | -31.5% | 2025-04-07 | 1.19 | 442 | 51% | +18.0% | +0.4% | 15% | 1% | 153 / 201 | 16.2 | 25 |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +28.7% | -28.9% | 2025-04-07 | 1.19 | 442 | 51% | +18.0% | +0.4% | 15% | 1% | 153 / 201 | 16.2 | 25 |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.7% | -30.4% | 2025-04-07 | 1.14 | 449 | 49% | +15.2% | +0.0% | 14% | 1% | 150 / 181 | 14.9 | 25 |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.3% | -27.5% | 2018-12-24 | 1.15 | 442 | 51% | +18.0% | +0.4% | 15% | 1% | 153 / 201 | 16.2 | 25 |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.6% | -32.7% | 2019-03-06 | 1.04 | 442 | 51% | +18.0% | +0.4% | 15% | 1% | 153 / 201 | 16.2 | 25 |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +26.3% | -28.5% | 2018-12-24 | 1.15 | 442 | 51% | +18.0% | +0.4% | 15% | 1% | 153 / 201 | 16.2 | 25 |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +30.4% | -35.1% | 2020-03-18 | 1.15 | 442 | 51% | +18.0% | +0.4% | 15% | 1% | 153 / 201 | 16.2 | 25 |
| Db10x2.Q100x25.U75x33.Dn30 | daily | Caution/Exit | drift | storm | +27.7% | -41.3% | 2026-11-25 | 1.13 | 869 | 36% | +7.5% | -2.8% | 7% | 0% | 55 / 95 | 15.0 | 25 |
| Db10x2.Q100x25.U75x33.Dn30 | daily | Caution/Exit | monthly EW | storm | +27.2% | -40.2% | 2026-11-25 | 1.14 | 869 | 36% | +7.5% | -2.8% | 7% | 0% | 55 / 95 | 15.0 | 25 |
| Db10x2.Q100x25.U75x33.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.1% | -36.7% | 2026-11-25 | 1.11 | 764 | 38% | +7.7% | -2.5% | 7% | 0% | 74 / 102 | 14.2 | 25 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.5% | -41.7% | 2020-03-12 | 1.10 | 514 | 43% | +11.7% | -2.8% | 12% | 1% | 101 / 143 | 13.4 | 25 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.2% | -42.1% | 2020-03-12 | 1.12 | 514 | 43% | +11.7% | -2.8% | 12% | 1% | 101 / 143 | 13.4 | 25 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -41.7% | 2020-04-09 | 1.02 | 455 | 42% | +9.9% | -3.3% | 11% | 0% | 99 / 142 | 11.8 | 25 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.2% | -42.7% | 2020-03-12 | 1.08 | 428 | 48% | +14.3% | -0.7% | 13% | 1% | 126 / 171 | 13.4 | 25 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.2% | -43.2% | 2020-03-12 | 1.12 | 428 | 48% | +14.3% | -0.7% | 13% | 1% | 126 / 171 | 13.4 | 25 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +27.5% | -38.2% | 2020-03-12 | 1.13 | 428 | 48% | +14.3% | -1.1% | 12% | 1% | 126 / 171 | 13.4 | 25 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.1% | -39.1% | 2020-04-09 | 1.05 | 396 | 45% | +11.7% | -2.1% | 12% | 0% | 117 / 159 | 11.5 | 25 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.7% | -40.1% | 2020-03-12 | 1.07 | 428 | 48% | +14.3% | -0.7% | 13% | 1% | 126 / 171 | 13.4 | 25 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.9% | -47.2% | 2020-03-05 | 0.95 | 428 | 48% | +14.3% | -0.7% | 13% | 1% | 126 / 171 | 13.4 | 25 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +24.7% | -44.1% | 2020-03-20 | 1.08 | 428 | 48% | +14.3% | -0.7% | 13% | 1% | 126 / 171 | 13.4 | 25 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +28.6% | -50.8% | 2020-03-20 | 1.09 | 428 | 48% | +14.3% | -0.7% | 13% | 1% | 126 / 171 | 13.4 | 25 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +33.1% | -29.3% | 2025-04-07 | 1.35 | 601 | 50% | +18.7% | +0.0% | 14% | 1% | 120 / 163 | 18.0 | 25 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +33.6% | -29.6% | 2025-04-07 | 1.36 | 601 | 50% | +18.2% | -0.2% | 14% | 1% | 120 / 163 | 18.0 | 25 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +41.7% | -29.3% | 2025-04-07 | 1.46 | 601 | 50% | +18.7% | +0.0% | 14% | 1% | 120 / 163 | 18.0 | 25 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +41.1% | -30.7% | 2023-10-27 | 1.45 | 601 | 50% | +18.2% | -0.2% | 14% | 1% | 120 / 163 | 18.0 | 25 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +29.2% | -31.6% | 2020-03-12 | 1.17 | 505 | 49% | +14.7% | -0.8% | 13% | 1% | 134 / 175 | 16.1 | 25 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +28.2% | -32.0% | 2020-03-12 | 1.19 | 505 | 49% | +14.7% | -0.8% | 13% | 1% | 134 / 175 | 16.1 | 25 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.0% | -32.4% | 2025-04-08 | 1.13 | 514 | 46% | +11.7% | -1.7% | 11% | 0% | 119 / 158 | 14.8 | 25 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.4% | -37.3% | 2020-04-09 | 1.06 | 391 | 48% | +12.3% | -1.0% | 10% | 1% | 126 / 160 | 11.5 | 25 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.3% | -37.2% | 2020-04-09 | 1.05 | 391 | 48% | +12.3% | -1.0% | 10% | 1% | 126 / 160 | 11.5 | 25 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.1% | -35.7% | 2016-05-06 | 0.99 | 369 | 49% | +10.9% | -0.5% | 10% | 1% | 125 / 155 | 10.5 | 25 |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | Caution/Exit | drift | storm | +29.9% | -31.5% | 2025-04-07 | 1.18 | 441 | 51% | +17.9% | +0.4% | 15% | 1% | 153 / 201 | 16.1 | 25 |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | Caution/Exit | monthly EW | storm | +28.7% | -28.9% | 2025-04-07 | 1.18 | 441 | 51% | +17.9% | +0.4% | 15% | 1% | 153 / 201 | 16.1 | 25 |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.7% | -30.4% | 2025-04-07 | 1.14 | 448 | 49% | +15.1% | +0.0% | 13% | 1% | 150 / 180 | 14.8 | 25 |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.3% | -27.5% | 2018-12-24 | 1.15 | 441 | 51% | +17.9% | +0.4% | 15% | 1% | 153 / 201 | 16.1 | 25 |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.6% | -32.7% | 2019-03-06 | 1.04 | 441 | 51% | +17.9% | +0.4% | 15% | 1% | 153 / 201 | 16.1 | 25 |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +26.2% | -28.5% | 2018-12-24 | 1.15 | 441 | 51% | +17.9% | +0.4% | 15% | 1% | 153 / 201 | 16.1 | 25 |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | Caution/Exit | monthly EW | none | +30.4% | -35.1% | 2020-03-18 | 1.15 | 441 | 51% | +17.9% | +0.4% | 15% | 1% | 153 / 201 | 16.1 | 25 |
| Db8.Q75.Dn30 | daily | Caution/Exit | drift | storm | +26.8% | -40.0% | 2026-11-25 | 1.15 | 929 | 36% | +7.9% | -2.9% | 8% | 0% | 55 / 95 | 16.0 | 26 |
| Db8.Q75.Dn30 | daily | Caution/Exit | monthly EW | storm | +26.6% | -38.2% | 2026-11-25 | 1.17 | 929 | 36% | +7.9% | -2.9% | 8% | 0% | 55 / 95 | 16.0 | 26 |
| Db8.Q75.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.0% | -35.8% | 2026-11-25 | 1.14 | 813 | 38% | +8.6% | -2.4% | 8% | 0% | 75 / 102 | 15.2 | 26 |
| Db8.Q75.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.3% | -30.2% | 2026-11-20 | 1.23 | 546 | 44% | +12.6% | -2.7% | 12% | 1% | 100 / 141 | 14.1 | 26 |
| Db8.Q75.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +29.1% | -28.5% | 2025-04-07 | 1.25 | 546 | 44% | +12.6% | -2.7% | 12% | 1% | 100 / 141 | 14.1 | 26 |
| Db8.Q75.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.8% | -29.4% | 2025-04-07 | 1.14 | 489 | 43% | +10.8% | -2.9% | 10% | 0% | 99 / 140 | 12.5 | 26 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.6% | -28.5% | 2025-04-07 | 1.20 | 453 | 47% | +15.5% | -1.4% | 14% | 2% | 128 / 172 | 14.3 | 26 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.3% | -28.0% | 2025-04-07 | 1.23 | 453 | 47% | +15.5% | -1.4% | 14% | 2% | 128 / 172 | 14.3 | 26 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +28.2% | -28.6% | 2025-04-07 | 1.22 | 453 | 47% | +15.3% | -1.9% | 13% | 2% | 128 / 172 | 14.3 | 26 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.9% | -33.1% | 2026-11-23 | 1.13 | 422 | 45% | +13.1% | -2.8% | 12% | 1% | 118 / 160 | 12.4 | 26 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.5% | -28.3% | 2018-12-24 | 1.21 | 453 | 47% | +15.5% | -1.4% | 14% | 2% | 128 / 172 | 14.3 | 26 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +22.4% | -36.5% | 2019-10-02 | 1.12 | 453 | 47% | +15.5% | -1.4% | 14% | 2% | 128 / 172 | 14.3 | 26 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +26.6% | -29.3% | 2018-12-24 | 1.23 | 453 | 47% | +15.5% | -1.4% | 14% | 2% | 128 / 172 | 14.3 | 26 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +29.8% | -35.8% | 2020-03-20 | 1.19 | 453 | 47% | +15.5% | -1.4% | 14% | 2% | 128 / 172 | 14.3 | 26 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +32.2% | -28.8% | 2025-04-07 | 1.38 | 647 | 50% | +19.3% | +0.0% | 15% | 1% | 123 / 166 | 19.6 | 26 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +32.7% | -29.3% | 2025-04-07 | 1.40 | 647 | 50% | +18.8% | -0.2% | 15% | 1% | 123 / 166 | 19.6 | 26 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +41.5% | -28.8% | 2025-04-07 | 1.53 | 647 | 50% | +19.3% | +0.0% | 15% | 1% | 123 / 166 | 19.6 | 26 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +41.4% | -29.3% | 2025-04-07 | 1.53 | 647 | 50% | +18.8% | -0.2% | 15% | 1% | 123 / 166 | 19.6 | 26 |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +29.1% | -31.9% | 2026-11-20 | 1.23 | 540 | 46% | +16.0% | -1.7% | 13% | 2% | 126 / 175 | 17.2 | 26 |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.9% | -29.1% | 2025-04-07 | 1.23 | 540 | 46% | +16.0% | -1.7% | 13% | 2% | 126 / 175 | 17.2 | 26 |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.9% | -30.5% | 2026-11-23 | 1.16 | 545 | 45% | +13.4% | -2.6% | 11% | 1% | 118 / 160 | 16.0 | 26 |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.9% | -36.0% | 2026-11-23 | 1.09 | 420 | 46% | +13.6% | -2.6% | 11% | 1% | 118 / 161 | 12.6 | 26 |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.5% | -33.8% | 2026-11-23 | 1.09 | 420 | 46% | +13.6% | -2.6% | 11% | 1% | 118 / 161 | 12.6 | 26 |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.9% | -32.7% | 2026-11-23 | 1.07 | 397 | 48% | +13.1% | -1.8% | 11% | 1% | 118 / 158 | 11.7 | 26 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | drift | storm | +29.6% | -31.5% | 2026-11-20 | 1.24 | 473 | 49% | +19.1% | -0.5% | 14% | 2% | 153 / 198 | 17.1 | 26 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | storm | +28.1% | -29.6% | 2026-11-20 | 1.23 | 473 | 49% | +19.1% | -0.5% | 14% | 2% | 153 / 198 | 17.1 | 26 |
| Db8.Q75.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.2% | -30.0% | 2025-04-07 | 1.21 | 482 | 48% | +17.2% | -0.8% | 13% | 2% | 124 / 179 | 15.8 | 26 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.3% | -27.3% | 2026-11-20 | 1.21 | 473 | 49% | +19.1% | -0.5% | 14% | 2% | 153 / 198 | 17.1 | 26 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.2% | -31.7% | 2019-10-08 | 1.11 | 473 | 49% | +19.1% | -0.5% | 14% | 2% | 153 / 198 | 17.1 | 26 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +26.1% | -28.4% | 2018-12-24 | 1.21 | 473 | 49% | +19.1% | -0.5% | 14% | 2% | 153 / 198 | 17.1 | 26 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | none | +29.3% | -33.2% | 2020-03-23 | 1.19 | 473 | 49% | +19.1% | -0.5% | 14% | 2% | 153 / 198 | 17.1 | 26 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit | drift | storm | +26.4% | -40.3% | 2026-11-25 | 1.10 | 877 | 35% | +7.5% | -3.2% | 7% | 0% | 52 / 93 | 14.9 | 25 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +26.1% | -38.5% | 2026-11-25 | 1.12 | 877 | 35% | +7.5% | -3.2% | 7% | 0% | 52 / 93 | 14.9 | 25 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.0% | -36.2% | 2026-11-25 | 1.11 | 763 | 37% | +8.2% | -2.5% | 7% | 0% | 70 / 101 | 14.1 | 25 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +29.6% | -30.2% | 2026-11-20 | 1.20 | 515 | 44% | +12.5% | -2.6% | 12% | 1% | 99 / 141 | 13.3 | 25 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +29.4% | -29.0% | 2025-04-07 | 1.22 | 515 | 44% | +12.5% | -2.6% | 12% | 1% | 99 / 141 | 13.3 | 25 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.8% | -29.0% | 2025-04-07 | 1.14 | 456 | 44% | +10.8% | -2.8% | 10% | 0% | 99 / 141 | 11.8 | 25 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.8% | -28.1% | 2025-04-07 | 1.18 | 425 | 48% | +15.8% | -0.8% | 14% | 2% | 128 / 173 | 13.5 | 25 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.6% | -27.5% | 2025-04-07 | 1.20 | 425 | 48% | +15.8% | -0.8% | 14% | 2% | 128 / 173 | 13.5 | 25 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +28.7% | -27.5% | 2025-04-07 | 1.21 | 425 | 48% | +15.8% | -0.8% | 13% | 2% | 128 / 173 | 13.5 | 25 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.0% | -29.9% | 2026-03-30 | 1.11 | 394 | 45% | +13.3% | -2.1% | 12% | 1% | 120 / 162 | 11.7 | 25 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.5% | -27.6% | 2018-12-24 | 1.18 | 425 | 48% | +15.8% | -0.8% | 14% | 2% | 128 / 173 | 13.5 | 25 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +22.1% | -33.8% | 2019-10-02 | 1.08 | 425 | 48% | +15.8% | -0.8% | 14% | 2% | 128 / 173 | 13.5 | 25 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +26.7% | -29.0% | 2022-02-23 | 1.19 | 425 | 48% | +15.8% | -0.8% | 14% | 2% | 128 / 173 | 13.5 | 25 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +30.9% | -35.9% | 2020-03-20 | 1.18 | 425 | 48% | +15.8% | -0.8% | 14% | 2% | 128 / 173 | 13.5 | 25 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +32.1% | -28.5% | 2025-04-07 | 1.35 | 613 | 50% | +19.6% | +0.0% | 15% | 1% | 126 / 166 | 18.7 | 25 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +32.8% | -28.3% | 2025-04-07 | 1.38 | 613 | 50% | +19.2% | +0.4% | 15% | 1% | 126 / 166 | 18.7 | 25 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +41.2% | -28.5% | 2025-04-07 | 1.49 | 613 | 50% | +19.6% | +0.0% | 15% | 1% | 126 / 166 | 18.7 | 25 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +41.3% | -28.3% | 2025-04-07 | 1.50 | 613 | 50% | +19.2% | +0.4% | 15% | 1% | 126 / 166 | 18.7 | 25 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.9% | -31.2% | 2025-04-07 | 1.18 | 504 | 46% | +15.8% | -1.6% | 13% | 3% | 127 / 174 | 16.0 | 25 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.8% | -29.8% | 2025-04-07 | 1.18 | 504 | 46% | +15.8% | -1.6% | 13% | 3% | 127 / 174 | 16.0 | 25 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.8% | -31.0% | 2025-04-08 | 1.12 | 509 | 45% | +13.1% | -2.3% | 11% | 1% | 117 / 159 | 14.8 | 25 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +27.9% | -36.7% | 2026-11-23 | 1.08 | 391 | 46% | +13.8% | -2.4% | 11% | 1% | 118 / 159 | 11.5 | 25 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +27.0% | -33.8% | 2026-11-23 | 1.08 | 391 | 46% | +13.8% | -2.4% | 11% | 1% | 118 / 159 | 11.5 | 25 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +26.4% | -33.6% | 2026-12-21 | 1.06 | 367 | 48% | +13.0% | -1.4% | 12% | 1% | 118 / 156 | 10.6 | 25 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | drift | storm | +29.4% | -32.2% | 2025-04-07 | 1.19 | 439 | 49% | +18.6% | -0.0% | 14% | 2% | 153 / 196 | 15.7 | 25 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +28.0% | -31.3% | 2016-02-09 | 1.18 | 439 | 49% | +18.6% | -0.0% | 14% | 2% | 153 / 196 | 15.7 | 25 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.4% | -30.4% | 2025-04-07 | 1.14 | 447 | 48% | +16.6% | -0.6% | 14% | 2% | 123 / 177 | 14.5 | 25 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.2% | -27.3% | 2025-04-07 | 1.16 | 439 | 49% | +18.6% | -0.0% | 14% | 2% | 153 / 196 | 15.7 | 25 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.0% | -31.7% | 2019-10-02 | 1.07 | 439 | 49% | +18.6% | -0.0% | 14% | 2% | 153 / 196 | 15.7 | 25 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +26.1% | -27.9% | 2018-12-24 | 1.16 | 439 | 49% | +18.6% | -0.0% | 14% | 2% | 153 / 196 | 15.7 | 25 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +29.7% | -34.5% | 2020-03-18 | 1.14 | 439 | 49% | +18.6% | -0.0% | 14% | 2% | 153 / 196 | 15.7 | 25 |
| S&P 500 | | | | | +12.3% | -33.9% | 2020-03-23 | 0.78 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db10.U75.Dn30 | Ab10.U75.An30 | Db10x5.Q100x50.U75x50.Dn30 | Db10x3.Q100x33.U75x50.Dn30 | Db10x2.Q100x25.U75x33.Dn30 | Db8.Q75.Dn30 | Db8x4.Q75x50.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +18.9% | +12.4% | +16.9% | +12.4% | +12.4% | +12.4% | +8.6% | +6.0% | +13.4% |
| 2013 | +50.4% | +45.3% | +56.3% | +45.3% | +45.3% | +45.3% | +44.2% | +48.0% | +29.6% |
| 2014 | +35.7% | +20.3% | +21.6% | +20.3% | +20.3% | +20.3% | +29.6% | +25.7% | +11.4% |
| 2015 | +18.5% | +18.0% | +20.6% | +18.0% | +18.0% | +18.0% | +17.9% | +19.0% | -0.7% |
| 2016 | +11.0% | +2.9% | +11.1% | +2.9% | +2.9% | +2.9% | +4.0% | +6.1% | +9.5% |
| 2017 | +70.4% | +56.4% | +65.5% | +56.4% | +56.4% | +56.4% | +70.8% | +71.4% | +19.4% |
| 2018 | +12.3% | +24.9% | +25.4% | +24.9% | +24.9% | +24.9% | +20.5% | +21.9% | -6.2% |
| 2019 | +34.2% | +1.5% | +16.0% | +1.5% | +1.5% | +1.5% | +24.8% | +29.7% | +28.9% |
| 2020 | +91.9% | +72.7% | +72.8% | +72.7% | +72.7% | +72.7% | +122.6% | +119.1% | +16.3% |
| 2021 | +33.4% | +55.2% | +50.0% | +55.2% | +55.2% | +55.2% | +34.1% | +29.4% | +26.9% |
| 2022 | -14.1% | -14.9% | -14.7% | -14.9% | -14.9% | -14.9% | -14.3% | -15.1% | -19.4% |
| 2023 | +33.4% | +43.6% | +49.8% | +42.4% | +43.9% | +43.2% | +43.6% | +42.8% | +24.2% |
| 2024 | +44.0% | +54.6% | +54.3% | +60.3% | +58.4% | +58.5% | +40.8% | +40.4% | +23.3% |
| 2025 | +13.4% | +21.1% | +13.2% | +25.1% | +26.4% | +26.4% | +15.6% | +19.8% | +16.4% |
| 2026 | +15.4% | +10.0% | +13.9% | +19.9% | +19.9% | +19.9% | +10.2% | +11.7% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db10.U75.Dn30 | Ab10.U75.An30 | Db10x5.Q100x50.U75x50.Dn30 | Db10x3.Q100x33.U75x50.Dn30 | Db10x2.Q100x25.U75x33.Dn30 | Db8.Q75.Dn30 | Db8x4.Q75x50.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +13.7% | +4.7% | +7.9% | +4.7% | +4.7% | +4.7% | +6.0% | +4.5% | +13.4% |
| 2013 | +47.4% | +53.1% | +61.5% | +53.1% | +53.1% | +53.1% | +33.6% | +38.7% | +29.6% |
| 2014 | +36.4% | +20.6% | +22.1% | +20.6% | +20.6% | +20.6% | +26.3% | +22.2% | +11.4% |
| 2015 | +18.4% | +17.4% | +19.1% | +17.4% | +17.4% | +17.4% | +19.4% | +17.6% | -0.7% |
| 2016 | +11.4% | +6.3% | +12.8% | +6.3% | +6.3% | +6.3% | +6.8% | +6.7% | +9.5% |
| 2017 | +63.9% | +54.4% | +60.8% | +54.4% | +54.4% | +54.4% | +69.0% | +68.5% | +19.4% |
| 2018 | +10.4% | +21.1% | +23.3% | +21.1% | +21.1% | +21.1% | +17.5% | +19.5% | -6.2% |
| 2019 | +32.1% | +34.7% | +34.3% | +33.3% | +33.3% | +33.3% | +30.0% | +38.9% | +28.9% |
| 2020 | +91.6% | +88.9% | +85.6% | +87.5% | +87.5% | +87.5% | +110.1% | +102.5% | +16.3% |
| 2021 | +33.8% | +32.5% | +30.5% | +32.5% | +32.5% | +32.5% | +31.2% | +28.4% | +26.9% |
| 2022 | -12.9% | -14.8% | -15.2% | -14.8% | -14.8% | -14.8% | -15.0% | -15.5% | -19.4% |
| 2023 | +41.7% | +45.9% | +50.6% | +46.9% | +47.3% | +46.8% | +48.0% | +48.4% | +24.2% |
| 2024 | +54.3% | +61.7% | +56.3% | +54.6% | +54.6% | +55.2% | +61.7% | +56.8% | +23.3% |
| 2025 | +18.3% | +24.1% | +10.9% | +28.6% | +28.6% | +28.6% | +18.9% | +22.5% | +16.4% |
| 2026 | +9.3% | +8.2% | +12.5% | +17.6% | +17.6% | +17.6% | +4.7% | +4.4% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db10.U75.Dn30 | Ab10.U75.An30 | Db10x5.Q100x50.U75x50.Dn30 | Db10x3.Q100x33.U75x50.Dn30 | Db10x2.Q100x25.U75x33.Dn30 | Db8.Q75.Dn30 | Db8x4.Q75x50.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2011 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.4% |
| 2012 | +19.9% | +12.8% | +17.3% | +12.8% | +12.8% | +12.8% | +8.9% | +6.3% | +13.4% |
| 2013 | +53.4% | +44.8% | +57.0% | +44.8% | +44.8% | +44.8% | +43.9% | +47.7% | +29.6% |
| 2014 | +39.9% | +19.8% | +29.0% | +19.8% | +19.8% | +19.8% | +29.3% | +25.4% | +11.4% |
| 2015 | +19.1% | +18.8% | +22.3% | +18.8% | +18.8% | +18.8% | +18.8% | +20.3% | -0.7% |
| 2016 | +9.0% | +1.0% | +8.7% | +1.0% | +1.0% | +1.0% | +1.6% | +3.5% | +9.5% |
| 2017 | +72.0% | +57.2% | +68.5% | +57.2% | +57.2% | +57.2% | +71.7% | +72.8% | +19.4% |
| 2018 | +12.3% | +26.2% | +25.9% | +26.2% | +26.2% | +26.2% | +21.3% | +23.2% | -6.2% |
| 2019 | +33.0% | +3.1% | +15.3% | +3.1% | +3.1% | +3.1% | +24.1% | +28.8% | +28.9% |
| 2020 | +98.4% | +79.1% | +78.4% | +79.1% | +79.1% | +79.1% | +132.1% | +128.6% | +16.3% |
| 2021 | +33.1% | +54.2% | +49.5% | +54.2% | +54.2% | +54.2% | +34.3% | +29.6% | +26.9% |
| 2022 | -14.4% | -15.2% | -14.9% | -15.2% | -15.2% | -15.2% | -14.4% | -15.3% | -19.4% |
| 2023 | +32.5% | +43.7% | +49.3% | +42.0% | +43.3% | +42.6% | +43.1% | +42.6% | +24.2% |
| 2024 | +44.0% | +52.8% | +52.2% | +56.8% | +55.6% | +55.8% | +41.2% | +40.4% | +23.3% |
| 2025 | +12.1% | +19.1% | +10.9% | +23.5% | +24.6% | +24.5% | +14.9% | +19.0% | +16.4% |
| 2026 | +15.1% | +9.0% | +13.7% | +18.5% | +18.5% | +18.5% | +11.0% | +11.5% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +37.3% | +125.6% | +33.4% | +50.7% |  | +61.8% |
| G15.Q75.G67 | daily | monthly EW | storm | +38.5% | +122.7% | +34.9% | +47.7% |  | +61.0% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +34.4% | +140.3% | +32.5% | +48.8% |  | +64.0% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +35.7% | +134.0% | +32.6% | +45.7% |  | +62.0% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +40.7% | +133.9% | +32.6% | +50.5% |  | +64.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +41.8% | +126.8% | +33.6% | +49.1% |  | +62.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +37.8% | +124.2% | +33.2% | +46.8% |  | +60.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +53.1% | +122.8% | +32.6% | +52.2% |  | +65.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +52.3% | +123.2% | +32.6% | +49.2% |  | +64.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +51.9% | +114.6% | +47.3% | +33.4% |  | +61.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +50.7% | +121.1% | +41.5% | +35.7% |  | +62.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +45.7% | +128.7% | +37.9% | +50.6% |  | +65.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +44.6% | +122.2% | +37.9% | +48.4% |  | +63.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +42.7% | +126.9% | +36.9% | +48.6% |  | +63.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +25.6% | +96.4% | +31.8% | +34.2% |  | +47.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +11.0% | +69.4% | +30.0% | +20.2% |  | +32.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +29.0% | +105.8% | +31.4% | +38.3% |  | +51.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +49.4% | +148.2% | +38.8% | +58.2% |  | +73.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +18.0% | +77.0% | +26.9% | +25.8% |  | +36.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +22.3% | +94.1% | +34.2% | +23.3% |  | +43.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +18.0% | +70.5% | +25.4% | +25.8% |  | +34.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +18.1% | +93.7% | +35.1% | +24.2% |  | +42.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +77.7% | +206.7% | +42.6% | +85.6% |  | +103.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +54.0% | +132.6% | +28.7% | +62.3% |  | +69.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +55.0% | +132.0% | +29.7% | +53.7% |  | +67.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +42.6% | +105.9% | +33.6% | +43.3% |  | +56.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +44.7% | +120.8% | +33.6% | +46.6% |  | +61.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +62.1% | +151.0% | +33.6% | +63.4% |  | +77.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +46.5% | +136.5% | +33.6% | +49.8% |  | +66.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +64.1% | +168.2% | +33.6% | +66.8% |  | +83.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +64.5% | +160.1% | +33.6% | +68.1% |  | +81.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +48.1% | +126.7% | +33.6% | +40.4% |  | +62.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +71.0% | +149.8% | +33.6% | +57.6% |  | +78.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +71.2% | +163.7% | +33.6% | +57.4% |  | +81.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +73.1% | +159.2% | +33.6% | +62.0% |  | +82.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +41.8% | +126.8% | +35.3% | +49.1% |  | +63.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +77.7% | +206.7% | +35.3% | +85.6% |  | +101.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +77.7% | +206.7% | +33.6% | +85.6% |  | +100.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +41.8% | +126.8% | +42.6% | +49.1% |  | +65.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +41.8% | +126.8% | +71.6% | +49.1% |  | +72.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +41.8% | +126.8% | +24.9% | +49.1% |  | +60.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +41.8% | +126.8% | +42.6% | +49.1% |  | +65.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +41.8% | +126.8% | +67.8% | +49.1% |  | +71.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +41.8% | +126.8% | +55.8% | +49.1% |  | +68.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +77.7% | +206.7% | +55.8% | +85.6% |  | +106.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +77.7% | +206.7% | +86.3% | +85.6% |  | +114.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +77.7% | +206.7% | +34.3% | +85.6% |  | +101.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +77.7% | +206.7% | +55.8% | +85.6% |  | +106.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +77.7% | +206.7% | +82.5% | +85.6% |  | +113.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +43.0% | +141.4% | +60.1% | +69.1% |  | +78.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +54.3% | +163.5% | +71.9% | +84.5% |  | +93.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +65.7% | +182.4% | +78.3% | +85.6% |  | +103.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +73.7% | +201.9% | +82.7% | +85.6% |  | +111.0% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +36.6% | +131.1% | +35.5% | +57.7% |  | +65.2% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +37.0% | +125.1% | +37.4% | +55.6% |  | +63.8% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +43.2% | +147.3% | +40.8% | +64.9% |  | +74.0% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +68.6% | +203.3% | +70.6% | +93.1% |  | +108.9% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +34.3% | +127.8% | +36.0% | +55.0% |  | +63.3% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +35.6% | +124.0% | +36.5% | +51.6% |  | +61.9% |
| G15.Q75.G67 | month-end | drift | storm | +39.6% | +138.7% | +40.5% | +59.8% |  | +69.6% |
| G15.Q75.G67 | month-end | monthly EW | storm | +40.1% | +128.0% | +41.3% | +55.6% |  | +66.2% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +22.7% | +98.0% | +40.2% | +40.7% |  | +50.4% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +7.2% | +71.3% | +39.0% | +26.8% |  | +36.1% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +25.7% | +107.2% | +41.8% | +45.4% |  | +55.0% |
| G15.Q75.G67 | month-end | monthly EW | none | +46.8% | +148.5% | +45.0% | +65.9% |  | +76.6% |
| Db10.U75.Dn30 | daily | drift | storm | +38.9% | +158.9% | +39.8% | +53.6% |  | +72.8% |
| Db10.U75.Dn30 | daily | monthly EW | storm | +38.9% | +152.1% | +39.7% | +50.6% |  | +70.3% |
| Db10.U75.Dn30 | daily, 3-day confirmation | drift | storm | +7.3% | +143.0% | +43.8% | +35.6% |  | +57.4% |
| Db10.U75.Dn30 | daily, 3-day confirmation | monthly EW | storm | +6.3% | +132.1% | +41.4% | +34.6% |  | +53.6% |
| Db10.U75.Dn30 | daily, 5-day confirmation | drift | storm | +11.2% | +147.5% | +44.7% | +38.9% |  | +60.6% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | storm | +9.3% | +138.2% | +44.5% | +39.5% |  | +57.9% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +12.7% | +133.1% | +46.5% | +39.9% |  | +58.1% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | -4.5% | +103.8% | +40.6% | +26.0% |  | +41.4% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | -17.0% | +73.4% | +36.6% | +13.2% |  | +26.5% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | trend half | -1.6% | +120.4% | +42.5% | +29.7% |  | +47.8% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | none | +15.8% | +177.2% | +50.8% | +47.8% |  | +72.9% |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | drift | storm | +34.4% | +146.1% | +44.9% | +58.9% |  | +71.1% |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +32.5% | +135.9% | +45.5% | +53.8% |  | +66.9% |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +32.4% | +145.9% | +35.0% | +44.5% |  | +64.4% |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +31.2% | +136.4% | +34.3% | +38.9% |  | +60.2% |
| Db10.U75.Dn30 | month-end | drift | storm | +44.2% | +156.5% | +46.0% | +56.9% |  | +75.9% |
| Db10.U75.Dn30 | month-end | monthly EW | storm | +43.3% | +141.5% | +46.0% | +49.5% |  | +70.1% |
| Db10.U75.Dn30 | month-end | monthly EW | storm + trend half | +25.2% | +107.3% | +41.1% | +36.5% |  | +52.6% |
| Db10.U75.Dn30 | month-end | monthly EW | storm + trend out | +8.9% | +77.2% | +36.3% | +24.2% |  | +36.7% |
| Db10.U75.Dn30 | month-end | monthly EW | trend half | +28.5% | +121.2% | +46.5% | +41.1% |  | +59.3% |
| Db10.U75.Dn30 | month-end | monthly EW | none | +50.6% | +173.3% | +53.6% | +59.4% |  | +84.2% |
| Ab10.U75.An30 | daily | drift | storm | +45.9% | +135.8% | +45.3% | +42.7% |  | +67.5% |
| Ab10.U75.An30 | daily | monthly EW | storm | +46.5% | +129.6% | +45.8% | +41.5% |  | +65.9% |
| Ab10.U75.An30 | daily, 3-day confirmation | drift | storm | +21.6% | +131.9% | +47.9% | +32.1% |  | +58.4% |
| Ab10.U75.An30 | daily, 3-day confirmation | monthly EW | storm | +22.9% | +124.2% | +46.1% | +30.7% |  | +56.0% |
| Ab10.U75.An30 | daily, 5-day confirmation | drift | storm | +24.6% | +132.8% | +50.0% | +30.4% |  | +59.5% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm | +25.3% | +126.5% | +50.3% | +30.5% |  | +58.2% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +22.3% | +124.3% | +50.8% | +30.5% |  | +57.0% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm + trend half | +9.3% | +94.7% | +47.2% | +19.5% |  | +42.7% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm + trend out | -5.1% | +66.4% | +44.1% | +8.9% |  | +28.6% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | trend half | +12.9% | +110.6% | +44.0% | +22.4% |  | +47.5% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | none | +33.2% | +163.6% | +52.5% | +37.0% |  | +71.6% |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | drift | storm | +38.9% | +129.0% | +50.6% | +44.0% |  | +65.6% |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | monthly EW | storm | +38.3% | +121.7% | +51.7% | +42.3% |  | +63.5% |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +38.6% | +131.9% | +39.2% | +33.2% |  | +60.8% |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +38.8% | +125.0% | +38.9% | +32.7% |  | +58.8% |
| Ab10.U75.An30 | month-end | drift | storm | +43.5% | +138.5% | +50.0% | +41.7% |  | +68.4% |
| Ab10.U75.An30 | month-end | monthly EW | storm | +42.7% | +125.6% | +50.5% | +36.8% |  | +63.9% |
| Ab10.U75.An30 | month-end | monthly EW | storm + trend half | +24.7% | +95.6% | +47.9% | +25.9% |  | +48.5% |
| Ab10.U75.An30 | month-end | monthly EW | storm + trend out | +8.5% | +68.8% | +45.3% | +15.5% |  | +34.5% |
| Ab10.U75.An30 | month-end | monthly EW | trend half | +28.0% | +107.7% | +50.4% | +29.7% |  | +54.0% |
| Ab10.U75.An30 | month-end | monthly EW | none | +50.0% | +153.2% | +54.6% | +45.1% |  | +75.7% |
| Db10x5.Q100x50.U75x50.Dn30 | daily | drift | storm | +37.8% | +158.9% | +38.4% | +80.0% |  | +78.8% |
| Db10x5.Q100x50.U75x50.Dn30 | daily | monthly EW | storm | +37.8% | +152.1% | +38.7% | +75.4% |  | +76.0% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | drift | storm | +9.2% | +143.0% | +42.7% | +70.7% |  | +66.4% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +8.2% | +132.1% | +40.7% | +67.4% |  | +62.1% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | drift | storm | +11.2% | +147.5% | +43.1% | +67.8% |  | +67.4% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +9.3% | +138.2% | +43.4% | +66.3% |  | +64.3% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +12.7% | +133.1% | +44.3% | +65.0% |  | +63.8% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | -4.5% | +103.8% | +37.7% | +48.6% |  | +46.4% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | -17.0% | +73.4% | +32.0% | +32.1% |  | +30.1% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | -1.6% | +120.4% | +42.6% | +53.4% |  | +53.7% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +15.8% | +177.2% | +54.7% | +76.9% |  | +81.2% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +31.2% | +146.1% | +43.7% | +85.4% |  | +76.6% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +29.0% | +135.9% | +44.2% | +79.4% |  | +72.1% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +29.6% | +145.9% | +27.7% | +72.0% |  | +68.8% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +28.6% | +136.4% | +27.7% | +64.3% |  | +64.3% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | drift | storm | +43.0% | +156.5% | +47.3% | +81.6% |  | +82.1% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | storm | +41.9% | +141.5% | +48.0% | +71.9% |  | +75.8% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | storm + trend half | +24.0% | +107.3% | +41.4% | +55.3% |  | +57.0% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | storm + trend out | +7.9% | +77.2% | +35.0% | +39.8% |  | +39.9% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | trend half | +27.3% | +120.8% | +48.8% | +60.6% |  | +64.4% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | none | +49.2% | +172.3% | +58.8% | +83.5% |  | +91.0% |
| Db10x3.Q100x33.U75x50.Dn30 | daily | drift | storm | +37.8% | +158.9% | +38.2% | +80.0% |  | +78.7% |
| Db10x3.Q100x33.U75x50.Dn30 | daily | monthly EW | storm | +37.8% | +152.1% | +38.7% | +75.4% |  | +76.0% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 3-day confirmation | drift | storm | +9.2% | +143.0% | +43.1% | +70.7% |  | +66.5% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +8.2% | +132.1% | +41.2% | +67.4% |  | +62.2% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | drift | storm | +11.2% | +147.5% | +44.5% | +67.8% |  | +67.8% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +9.3% | +138.2% | +45.1% | +66.3% |  | +64.7% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +12.7% | +133.1% | +45.9% | +65.0% |  | +64.2% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | -4.5% | +103.8% | +38.9% | +48.6% |  | +46.7% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | -17.0% | +73.4% | +32.8% | +32.1% |  | +30.3% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | -1.6% | +120.4% | +43.9% | +53.4% |  | +54.0% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +15.8% | +177.2% | +56.5% | +76.9% |  | +81.6% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +31.2% | +146.1% | +44.8% | +85.4% |  | +76.9% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +29.0% | +135.9% | +45.5% | +79.4% |  | +72.5% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +29.6% | +145.9% | +28.6% | +72.0% |  | +69.0% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +28.6% | +136.4% | +28.8% | +64.3% |  | +64.5% |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | drift | storm | +43.0% | +156.5% | +47.7% | +81.6% |  | +82.2% |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | monthly EW | storm | +41.9% | +141.5% | +48.4% | +71.9% |  | +75.9% |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | monthly EW | storm + trend half | +24.0% | +107.3% | +41.6% | +55.3% |  | +57.1% |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | monthly EW | storm + trend out | +7.9% | +77.2% | +35.0% | +39.8% |  | +40.0% |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | monthly EW | trend half | +27.3% | +120.8% | +49.0% | +60.6% |  | +64.4% |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | monthly EW | none | +49.2% | +172.3% | +59.2% | +83.5% |  | +91.1% |
| Db10x2.Q100x25.U75x33.Dn30 | daily | drift | storm | +37.8% | +158.9% | +37.9% | +80.0% |  | +78.7% |
| Db10x2.Q100x25.U75x33.Dn30 | daily | monthly EW | storm | +37.8% | +152.1% | +38.1% | +75.4% |  | +75.8% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 3-day confirmation | drift | storm | +9.2% | +143.0% | +41.7% | +70.7% |  | +66.1% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 3-day confirmation | monthly EW | storm | +8.2% | +132.1% | +40.0% | +67.4% |  | +61.9% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | drift | storm | +11.2% | +147.5% | +43.9% | +67.8% |  | +67.6% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | monthly EW | storm | +9.3% | +138.2% | +44.5% | +66.3% |  | +64.5% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +12.7% | +133.1% | +45.3% | +65.0% |  | +64.0% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | -4.5% | +103.8% | +38.3% | +48.6% |  | +46.5% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | -17.0% | +73.4% | +32.2% | +32.1% |  | +30.2% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | monthly EW | trend half | -1.6% | +120.4% | +43.3% | +53.4% |  | +53.9% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | monthly EW | none | +15.8% | +177.2% | +55.9% | +76.9% |  | +81.5% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation, list join | drift | storm | +31.2% | +146.1% | +44.6% | +85.5% |  | +76.8% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +29.0% | +135.9% | +45.2% | +79.4% |  | +72.4% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +29.6% | +145.9% | +28.6% | +72.0% |  | +69.0% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +28.6% | +136.4% | +28.8% | +64.3% |  | +64.5% |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | drift | storm | +43.0% | +156.5% | +47.5% | +81.6% |  | +82.1% |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | monthly EW | storm | +41.9% | +141.5% | +48.0% | +71.9% |  | +75.8% |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | monthly EW | storm + trend half | +24.0% | +107.3% | +41.0% | +55.3% |  | +56.9% |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | monthly EW | storm + trend out | +7.9% | +77.2% | +34.3% | +39.8% |  | +39.8% |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | monthly EW | trend half | +27.3% | +120.8% | +48.4% | +60.6% |  | +64.3% |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | monthly EW | none | +49.2% | +172.3% | +58.8% | +83.5% |  | +91.0% |
| Db8.Q75.Dn30 | daily | drift | storm | +33.1% | +163.8% | +42.8% | +50.7% |  | +72.6% |
| Db8.Q75.Dn30 | daily | monthly EW | storm | +34.0% | +160.5% | +44.2% | +47.9% |  | +71.7% |
| Db8.Q75.Dn30 | daily, 3-day confirmation | drift | storm | +28.7% | +185.3% | +46.4% | +41.9% |  | +75.5% |
| Db8.Q75.Dn30 | daily, 3-day confirmation | monthly EW | storm | +29.8% | +178.4% | +45.8% | +40.1% |  | +73.6% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | drift | storm | +31.1% | +181.7% | +43.5% | +42.6% |  | +74.7% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | storm | +31.8% | +170.0% | +44.0% | +42.5% |  | +72.1% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +29.2% | +161.3% | +45.3% | +39.3% |  | +68.8% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +17.7% | +128.0% | +42.4% | +27.7% |  | +53.9% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +4.8% | +91.5% | +40.7% | +13.8% |  | +37.7% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +20.7% | +138.8% | +43.4% | +32.0% |  | +58.7% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | none | +38.5% | +195.1% | +48.6% | +52.2% |  | +83.6% |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | drift | storm | +32.2% | +170.4% | +47.4% | +64.8% |  | +78.7% |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +32.5% | +160.6% | +48.6% | +57.9% |  | +74.9% |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +36.0% | +156.7% | +45.7% | +34.9% |  | +68.3% |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +37.6% | +152.0% | +46.2% | +32.5% |  | +67.1% |
| Db8.Q75.Dn30 | month-end | drift | storm | +36.9% | +160.3% | +47.1% | +61.9% |  | +76.5% |
| Db8.Q75.Dn30 | month-end | monthly EW | storm | +36.7% | +144.0% | +48.1% | +53.6% |  | +70.6% |
| Db8.Q75.Dn30 | month-end | monthly EW | storm + trend half | +21.2% | +109.5% | +45.0% | +39.5% |  | +53.8% |
| Db8.Q75.Dn30 | month-end | monthly EW | storm + trend out | +7.2% | +79.0% | +41.8% | +26.2% |  | +38.5% |
| Db8.Q75.Dn30 | month-end | monthly EW | trend half | +24.0% | +117.5% | +48.3% | +44.4% |  | +58.6% |
| Db8.Q75.Dn30 | month-end | monthly EW | none | +42.9% | +161.9% | +52.1% | +64.3% |  | +80.3% |
| Db8x4.Q75x50.Dn30 | daily | drift | storm | +33.6% | +163.2% | +41.1% | +58.9% |  | +74.2% |
| Db8x4.Q75x50.Dn30 | daily | monthly EW | storm | +34.3% | +160.0% | +42.6% | +56.1% |  | +73.3% |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | drift | storm | +33.5% | +178.8% | +45.8% | +46.2% |  | +76.1% |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +35.4% | +172.3% | +44.4% | +44.8% |  | +74.2% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | drift | storm | +36.7% | +178.7% | +43.3% | +45.0% |  | +75.9% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +37.6% | +167.6% | +43.5% | +45.0% |  | +73.4% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +34.8% | +160.1% | +45.0% | +43.3% |  | +70.8% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +22.6% | +127.0% | +39.8% | +29.8% |  | +54.8% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +9.0% | +91.6% | +36.1% | +15.7% |  | +38.1% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +25.8% | +137.8% | +41.8% | +34.2% |  | +59.9% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +44.6% | +192.6% | +50.3% | +54.7% |  | +85.5% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +35.2% | +169.1% | +44.4% | +67.1% |  | +79.0% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +35.6% | +159.3% | +45.3% | +60.8% |  | +75.3% |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +37.8% | +156.7% | +34.8% | +60.7% |  | +72.5% |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +39.0% | +152.0% | +34.9% | +54.0% |  | +70.0% |
| Db8x4.Q75x50.Dn30 | month-end | drift | storm | +46.0% | +163.1% | +47.1% | +64.6% |  | +80.2% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm | +46.9% | +146.3% | +49.3% | +56.7% |  | +74.8% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm + trend half | +30.2% | +111.5% | +44.3% | +42.3% |  | +57.1% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm + trend out | +15.1% | +80.7% | +39.4% | +28.7% |  | +41.0% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | trend half | +33.2% | +121.9% | +49.3% | +47.2% |  | +62.9% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | none | +53.5% | +170.0% | +56.7% | +67.3% |  | +86.9% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -24.9% | -23.3% | -20.1% | -26.2% | -26.6% |
| G15.Q75.G67 | storm [executed one close later] | -25.8% | -22.0% | -21.9% | -28.2% | -26.0% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -24.9% | -22.3% | -19.8% | -25.7% | -25.3% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -24.1% | -22.3% | -19.0% | -24.7% | -24.3% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -22.4% | -22.8% | -21.9% | -17.2% | -23.1% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -23.0% | -23.3% | -22.9% | -19.3% | -25.3% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -26.8% | -23.3% | -20.9% | -25.1% | -31.7% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -27.8% | -23.3% | -20.2% | -25.0% | -28.3% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -26.2% | -23.5% | -20.2% | -24.9% | -28.3% |
| G15.Q75.G67 | storm + trend half | -26.8% | -18.4% | -20.1% | -23.7% | -24.2% |
| G15.Q75.G67 | storm + trend out | -29.3% | -13.4% | -20.1% | -21.3% | -23.4% |
| G15.Q75.G67 | trend half | -28.4% | -24.9% | -26.4% | -24.2% | -24.2% |
| G15.Q75.G67 | none | -28.2% | -35.4% | -35.8% | -27.2% | -26.6% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -20.5% | -14.6% | -19.1% | -20.1% | -19.8% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -20.9% | -16.8% | -20.1% | -22.4% | -24.9% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -20.5% | -14.6% | -24.0% | -20.1% | -19.8% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -22.9% | -21.3% | -17.8% | -20.8% | -19.8% |
| G15.Q75.G67 | storm, V-shape 2x all | -24.9% | -23.3% | -20.1% | -26.2% | -26.6% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -24.9% | -23.3% | -20.1% | -26.2% | -26.6% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -24.9% | -23.3% | -20.1% | -26.2% | -26.6% |
| G15.Q75.G67 | storm + V 1x all | -24.9% | -23.0% | -20.1% | -26.2% | -26.6% |
| G15.Q75.G67 | storm + V 2x top-quartile | -24.9% | -23.0% | -20.1% | -26.2% | -26.6% |
| G15.Q75.G67 | storm + V 2x all | -24.9% | -23.0% | -20.1% | -26.2% | -26.6% |
| G15.Q75.G67 | storm + V 3x top-quartile | -24.9% | -23.0% | -20.1% | -26.2% | -26.6% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -24.9% | -23.0% | -20.1% | -26.2% | -26.6% |
| G15.Q75.G67 | storm + V stop-sized all | -24.9% | -23.0% | -20.1% | -26.2% | -26.6% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -24.9% | -23.3% | -20.1% | -26.2% | -26.6% |
| G15.Q75.G67 | storm + V 2x all, index exit | -24.9% | -23.3% | -20.1% | -26.2% | -26.6% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -24.9% | -23.3% | -20.1% | -26.2% | -26.6% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -24.9% | -23.3% | -20.1% | -26.2% | -26.6% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -24.9% | -23.3% | -20.1% | -26.2% | -26.6% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -24.9% | -23.3% | -20.1% | -26.2% | -26.6% |
| G15.Q75.G67 | storm, 2x in V windows | -24.9% | -23.3% | -20.1% | -26.2% | -26.6% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -24.9% | -23.3% | -20.1% | -26.2% | -26.6% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -24.9% | -23.3% | -20.1% | -26.2% | -26.6% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -24.9% | -23.3% | -20.1% | -26.2% | -26.6% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -24.9% | -23.3% | -20.1% | -26.2% | -26.6% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -24.9% | -23.3% | -20.1% | -26.2% | -26.6% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -24.9% | -23.3% | -20.1% | -26.2% | -26.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -24.9% | -23.3% | -20.1% | -26.2% | -26.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -24.9% | -23.3% | -20.1% | -26.2% | -26.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -24.9% | -23.3% | -20.1% | -26.2% | -26.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -24.9% | -23.3% | -20.1% | -26.2% | -26.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -24.9% | -23.3% | -20.1% | -26.2% | -26.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | -24.9% | -23.3% | -20.1% | -26.2% | -26.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | -24.9% | -23.3% | -20.1% | -26.2% | -26.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | -24.9% | -23.3% | -20.1% | -26.2% | -26.6% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | -24.9% | -23.3% | -20.1% | -26.2% | -26.6% |
| Db10.U75.Dn30 | storm | -23.5% | -25.5% | -20.8% | -24.0% | -25.5% |
| Db10.U75.Dn30 | storm [executed one close later] | -24.3% | -23.9% | -21.4% | -24.7% | -24.2% |
| Db10.U75.Dn30 | storm + trend half | -26.3% | -21.4% | -20.8% | -22.0% | -23.0% |
| Db10.U75.Dn30 | storm + trend out | -29.7% | -17.4% | -20.8% | -20.1% | -22.4% |
| Db10.U75.Dn30 | trend half | -28.0% | -26.6% | -29.8% | -22.4% | -23.0% |
| Db10.U75.Dn30 | none | -27.2% | -35.5% | -37.9% | -24.8% | -25.5% |
| Ab10.U75.An30 | storm | -24.9% | -23.7% | -21.3% | -22.6% | -24.8% |
| Ab10.U75.An30 | storm [executed one close later] | -26.5% | -22.1% | -21.6% | -24.2% | -23.6% |
| Ab10.U75.An30 | storm + trend half | -27.0% | -20.0% | -21.3% | -20.9% | -22.7% |
| Ab10.U75.An30 | storm + trend out | -29.8% | -16.4% | -21.3% | -19.2% | -22.3% |
| Ab10.U75.An30 | trend half | -28.2% | -25.2% | -30.3% | -21.4% | -22.7% |
| Ab10.U75.An30 | none | -27.5% | -33.7% | -36.9% | -23.7% | -24.8% |
| Db10x5.Q100x50.U75x50.Dn30 | storm | -23.5% | -25.5% | -20.8% | -26.4% | -27.0% |
| Db10x5.Q100x50.U75x50.Dn30 | storm [executed one close later] | -24.3% | -23.9% | -21.4% | -26.9% | -25.5% |
| Db10x5.Q100x50.U75x50.Dn30 | storm + trend half | -26.3% | -21.4% | -20.8% | -23.9% | -24.3% |
| Db10x5.Q100x50.U75x50.Dn30 | storm + trend out | -29.7% | -17.4% | -20.8% | -21.6% | -23.4% |
| Db10x5.Q100x50.U75x50.Dn30 | trend half | -28.0% | -26.6% | -27.7% | -24.3% | -24.3% |
| Db10x5.Q100x50.U75x50.Dn30 | none | -27.2% | -35.5% | -34.1% | -27.1% | -27.0% |
| Db10x3.Q100x33.U75x50.Dn30 | storm | -23.5% | -25.5% | -20.8% | -26.4% | -27.0% |
| Db10x3.Q100x33.U75x50.Dn30 | storm [executed one close later] | -24.3% | -23.9% | -21.4% | -26.9% | -25.5% |
| Db10x3.Q100x33.U75x50.Dn30 | storm + trend half | -26.3% | -21.4% | -20.8% | -23.9% | -24.3% |
| Db10x3.Q100x33.U75x50.Dn30 | storm + trend out | -29.7% | -17.4% | -20.8% | -21.6% | -23.4% |
| Db10x3.Q100x33.U75x50.Dn30 | trend half | -28.0% | -26.6% | -27.7% | -24.3% | -24.3% |
| Db10x3.Q100x33.U75x50.Dn30 | none | -27.2% | -35.5% | -34.1% | -27.1% | -27.0% |
| Db10x2.Q100x25.U75x33.Dn30 | storm | -23.5% | -25.5% | -20.8% | -26.4% | -27.0% |
| Db10x2.Q100x25.U75x33.Dn30 | storm [executed one close later] | -24.3% | -23.9% | -21.4% | -26.9% | -25.5% |
| Db10x2.Q100x25.U75x33.Dn30 | storm + trend half | -26.3% | -21.4% | -20.8% | -23.9% | -24.3% |
| Db10x2.Q100x25.U75x33.Dn30 | storm + trend out | -29.7% | -17.4% | -20.8% | -21.6% | -23.4% |
| Db10x2.Q100x25.U75x33.Dn30 | trend half | -28.0% | -26.6% | -27.7% | -24.3% | -24.3% |
| Db10x2.Q100x25.U75x33.Dn30 | none | -27.2% | -35.5% | -34.1% | -27.1% | -27.0% |
| Db8.Q75.Dn30 | storm | -26.0% | -25.3% | -19.9% | -26.8% | -27.1% |
| Db8.Q75.Dn30 | storm [executed one close later] | -27.2% | -23.9% | -20.9% | -27.5% | -26.4% |
| Db8.Q75.Dn30 | storm + trend half | -28.3% | -20.1% | -19.9% | -24.2% | -24.6% |
| Db8.Q75.Dn30 | storm + trend out | -31.2% | -14.7% | -19.9% | -21.8% | -23.0% |
| Db8.Q75.Dn30 | trend half | -29.3% | -25.6% | -25.2% | -24.5% | -24.6% |
| Db8.Q75.Dn30 | none | -28.2% | -35.8% | -32.9% | -27.4% | -27.1% |
| Db8x4.Q75x50.Dn30 | storm | -25.3% | -25.8% | -22.4% | -26.3% | -27.0% |
| Db8x4.Q75x50.Dn30 | storm [executed one close later] | -26.6% | -24.2% | -22.9% | -26.5% | -26.0% |
| Db8x4.Q75x50.Dn30 | storm + trend half | -27.6% | -21.0% | -22.4% | -23.8% | -24.8% |
| Db8x4.Q75x50.Dn30 | storm + trend out | -30.6% | -16.2% | -22.4% | -21.5% | -23.5% |
| Db8x4.Q75x50.Dn30 | trend half | -28.7% | -26.2% | -28.7% | -24.0% | -24.8% |
| Db8x4.Q75x50.Dn30 | none | -27.6% | -35.9% | -31.9% | -26.7% | -27.0% |
| exposure: storm (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.4% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 46; median capture 32%, median share of time held 39%, median round trips 5, median re-buy price vs the previous exit +30.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| 6857.T | 2012-06-29 → 2026-11-18 | 14.4 | 2 | 4% | +5241% | -24% | -7% | -59% | -16% | -9% | +6967% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 9 | 45% | +5097% | +692% | 52% | -85% | -23% | +191% | +21% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 26% | +3634% | +11% | 3% | -66% | -15% | +25% | +104% |
| BAJFINANCE.NS | 2013-06-12 → 2023-11-24 | 10.5 | 8 | 39% | +3333% | +195% | 31% | -65% | -14% | +146% | +23% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 5 | 24% | +3131% | +15% | 4% | -48% | -16% | +67% | +65% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 4 | 34% | +2985% | +233% | 35% | -46% | -9% | +240% | +127% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 10 | 35% | +2783% | +91% | 19% | -59% | -18% | +45% | +17% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 36% | +2351% | +14% | 4% | -69% | -27% | +37% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| SMCI | 2015-04-20 → 2024-04-25 | 9.0 | 3 | 13% | +2025% | +454% | 56% | -69% | -17% | +159% | +114% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| PERSISTENT.NS | 2013-02-25 → 2024-04-26 | 11.2 | 3 | 19% | +1695% | +49% | 14% | -56% | -8% | +46% | +287% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +232% | 43% | -51% | -14% | +104% | +12% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 50% | +1331% | +50% | 15% | -48% | -14% | +46% | +50% |
| DXCM | 2013-11-13 → 2023-08-14 | 9.7 | 7 | 37% | +1275% | +267% | 50% | -58% | -16% | +88% | +17% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 8 | 48% | +1234% | +151% | 36% | -34% | -13% | +97% | +15% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 2 | 9% | +1218% | +13% | 5% | -58% | -9% | +23% | +1071% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 48% | +1178% | +180% | 40% | -48% | -23% | +105% | +27% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 19% | +1130% | +16% | 6% | -56% | -4% | +14% | +237% |
| GVT&D.NS | 2014-03-24 → 2026-07-30 | 12.4 | 3 | 17% | +1118% | +130% | 33% | -92% | -5% | +114% | +165% |
| TRENT.NS | 2019-12-05 → 2024-11-22 | 5.0 | 4 | 47% | +1025% | +270% | 54% | -52% | -6% | +276% | +29% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 45% | +986% | +38% | 13% | -51% | -19% | +83% | +20% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 41% | +914% | +444% | 73% | -83% | -1% | +91% | +36% |
| CRDO | 2023-01-30 → 2026-09-08 | 3.6 | 5 | 23% | +891% | -54% | -33% | -62% | -41% | +58% | +50% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 54% | +856% | +84% | 27% | -37% | -21% | +43% | +30% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 50; median capture 34%, median share of time held 43%, median round trips 6, median re-buy price vs the previous exit +25.2% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| 6857.T | 2012-06-29 → 2026-11-18 | 14.4 | 2 | 4% | +5241% | -24% | -7% | -59% | -16% | -9% | +6967% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 9 | 45% | +5097% | +692% | 52% | -85% | -23% | +191% | +21% |
| PANW | 2014-02-07 → 2026-12-31 | 12.9 | 13 | 47% | +4546% | +186% | 27% | -48% | -23% | +105% | +24% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 31% | +3634% | +46% | 11% | -66% | -15% | +40% | +89% |
| BAJFINANCE.NS | 2013-06-12 → 2023-11-24 | 10.5 | 9 | 43% | +3333% | +217% | 33% | -65% | -14% | +146% | +22% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 5 | 30% | +3131% | +57% | 13% | -48% | -16% | +67% | +39% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 5 | 57% | +2985% | +723% | 61% | -46% | -9% | +240% | +24% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 10 | 36% | +2783% | +135% | 25% | -59% | -18% | +45% | +15% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 16 | 41% | +2351% | +29% | 8% | -69% | -27% | +37% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| SMCI | 2015-04-20 → 2024-04-25 | 9.0 | 3 | 13% | +2025% | +454% | 56% | -69% | -17% | +159% | +114% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| HEI | 2013-01-30 → 2026-12-31 | 13.9 | 10 | 46% | +1739% | +253% | 43% | -58% | -14% | +147% | +15% |
| PERSISTENT.NS | 2013-02-25 → 2024-04-26 | 11.2 | 3 | 19% | +1695% | +49% | 14% | -56% | -8% | +46% | +287% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +232% | 43% | -51% | -14% | +104% | +12% |
| ASML.AS | 2012-02-14 → 2024-07-30 | 12.5 | 7 | 35% | +1577% | +128% | 29% | -56% | -4% | +116% | +26% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 35% | +1303% | +234% | 46% | -58% | -16% | +88% | +12% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 9 | 52% | +1234% | +129% | 32% | -34% | -13% | +97% | +16% |
| URI | 2013-05-10 → 2024-12-24 | 11.6 | 6 | 21% | +1177% | +58% | 18% | -64% | -16% | +55% | +16% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |
| GVT&D.NS | 2014-03-24 → 2026-07-30 | 12.4 | 3 | 17% | +1118% | +130% | 33% | -92% | -5% | +114% | +165% |
| TDG | 2012-01-12 → 2021-08-18 | 9.6 | 5 | 69% | +1091% | +313% | 57% | -63% | -5% | +215% | +25% |
| TRENT.NS | 2019-12-05 → 2024-11-22 | 5.0 | 5 | 57% | +1025% | +236% | 50% | -52% | -12% | +276% | +28% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 45% | +986% | +38% | 13% | -51% | -19% | +83% | +20% |
| UTHR | 2012-07-25 → 2026-07-01 | 13.9 | 6 | 23% | +986% | +96% | 28% | -60% | -8% | +59% | +31% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 59% | +931% | +278% | 57% | -68% | -10% | +68% | +31% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 55; median capture 40%, median share of time held 61%, median round trips 3, median re-buy price vs the previous exit +42.9% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 5 | 70% | +9097% | +1525% | 62% | -64% | -9% | +314% | +45% |
| 6857.T | 2012-06-29 → 2026-12-31 | 14.5 | 3 | 18% | +5138% | +138% | 22% | -59% | -16% | +81% | +370% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 4 | 73% | +5097% | +1091% | 63% | -85% | -19% | +234% | +18% |
| AXON | 2013-08-20 → 2026-07-31 | 12.9 | 8 | 61% | +4755% | +250% | 32% | -60% | -38% | +72% | +34% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 63% | +4069% | +1421% | 73% | -52% | -27% | +574% | +72% |
| NVDA | 2017-05-16 → 2026-12-31 | 9.6 | 3 | 68% | +3894% | +169% | 27% | -66% | -24% | +210% | +287% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 40% | +3341% | +273% | 37% | -48% | +63% | +129% | +822% |
| BAJFINANCE.NS | 2013-06-12 → 2023-11-24 | 10.5 | 4 | 62% | +3333% | +856% | 64% | -65% | -13% | +1179% | +36% |
| TDG | 2012-01-12 → 2025-11-28 | 13.9 | 4 | 48% | +3132% | +204% | 32% | -63% | -20% | +238% | +163% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 3 | 12% | +2893% | +14% | 4% | -54% | -7% | +22% | +539% |
| PERSISTENT.NS | 2013-02-25 → 2026-02-12 | 13.0 | 3 | 30% | +2576% | +122% | 24% | -56% | -8% | +118% | +287% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 11 | 65% | +2351% | +277% | 41% | -69% | -23% | +311% | +14% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 2 | 58% | +1997% | +550% | 62% | -53% | -9% | +616% | +223% |
| META | 2013-08-15 → 2026-04-30 | 12.7 | 8 | 61% | +1587% | +210% | 40% | -77% | -15% | +134% | +25% |
| FTAI | 2019-11-05 → 2026-11-30 | 7.1 | 2 | 32% | +1523% | -28% | -12% | -73% | -34% | +9% | +2151% |
| NOW | 2014-01-14 → 2025-09-30 | 11.7 | 8 | 69% | +1497% | +644% | 72% | -51% | -14% | +602% | +11% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 8 | 65% | +1443% | +177% | 37% | -48% | -23% | +142% | +27% |
| NVMI.TA | 2017-09-13 → 2026-09-30 | 9.0 | 3 | 61% | +1419% | +35% | 11% | -52% | -10% | +38% | +236% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| DXCM | 2013-11-13 → 2023-08-14 | 9.7 | 5 | 73% | +1275% | +609% | 75% | -58% | -16% | +173% | +26% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 4 | 73% | +1234% | +397% | 62% | -34% | -8% | +365% | +15% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 3 | 30% | +1218% | +84% | 24% | -58% | -9% | +63% | +181% |
| TSLA | 2014-02-13 → 2023-01-31 | 9.0 | 3 | 52% | +1202% | +265% | 50% | -74% | -5% | +221% | +95% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 3 | 87% | +1153% | +681% | 81% | -47% | -2% | +430% | +27% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 24% | +1130% | -11% | -5% | -56% | -13% | +7% | +237% |
| URI | 2013-02-07 → 2025-03-31 | 12.1 | 3 | 30% | +1126% | +5% | 2% | -64% | -9% | +28% | +319% |
| GVT&D.NS | 2014-03-24 → 2026-12-31 | 12.8 | 2 | 20% | +1068% | +195% | 44% | -92% | +38% | +114% | +297% |
| ARES | 2015-06-17 → 2025-03-10 | 9.7 | 4 | 32% | +969% | +81% | 25% | -44% | -14% | +85% | +20% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 63% | +931% | +291% | 58% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 5 | 51% | +914% | +704% | 90% | -83% | -1% | +157% | +24% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 49; median capture 38%, median share of time held 51%, median round trips 4, median re-buy price vs the previous exit +36.2% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 5 | 70% | +9097% | +1525% | 62% | -64% | -9% | +314% | +45% |
| 6857.T | 2012-06-29 → 2026-12-31 | 14.5 | 2 | 6% | +5138% | -10% | -3% | -59% | -16% | +7% | +5736% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 5 | 68% | +5097% | +806% | 56% | -85% | -19% | +191% | +25% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 62% | +4069% | +1200% | 69% | -52% | -27% | +406% | +25% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 3 | 38% | +3341% | +161% | 27% | -48% | +5% | +63% | +432% |
| BAJFINANCE.NS | 2013-06-12 → 2023-11-24 | 10.5 | 6 | 46% | +3333% | +215% | 32% | -65% | -13% | +146% | +36% |
| TDG | 2012-01-12 → 2025-11-28 | 13.9 | 3 | 38% | +3132% | +217% | 33% | -63% | -9% | +238% | +397% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 3 | 12% | +2893% | +14% | 4% | -54% | -7% | +22% | +539% |
| NVDA | 2017-12-27 → 2026-12-31 | 9.0 | 4 | 51% | +2664% | -54% | -23% | -66% | -41% | +14% | +315% |
| PERSISTENT.NS | 2013-02-25 → 2026-02-12 | 13.0 | 3 | 30% | +2576% | +122% | 24% | -56% | -8% | +118% | +287% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 11 | 65% | +2351% | +277% | 41% | -69% | -23% | +311% | +14% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 2 | 58% | +1997% | +550% | 62% | -53% | -9% | +616% | +223% |
| AXON | 2015-01-05 → 2026-07-31 | 11.6 | 8 | 56% | +1954% | +48% | 13% | -60% | -38% | +67% | +34% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| FTAI | 2019-11-05 → 2026-11-30 | 7.1 | 2 | 32% | +1523% | -28% | -12% | -73% | -34% | +9% | +2151% |
| NOW | 2014-01-14 → 2025-09-30 | 11.7 | 8 | 69% | +1497% | +644% | 72% | -51% | -14% | +602% | +11% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 9 | 43% | +1443% | +136% | 31% | -48% | -23% | +105% | +28% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| DXCM | 2013-11-13 → 2023-08-14 | 9.7 | 5 | 73% | +1275% | +609% | 75% | -58% | -16% | +173% | +26% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 4 | 73% | +1234% | +397% | 62% | -34% | -8% | +365% | +15% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 3 | 19% | +1218% | +22% | 8% | -58% | -9% | +23% | +273% |
| TSLA | 2014-02-13 → 2023-01-31 | 9.0 | 3 | 52% | +1202% | +265% | 50% | -74% | -5% | +221% | +95% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 5 | 81% | +1153% | +411% | 64% | -47% | -8% | +140% | +27% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 23% | +1130% | -25% | -12% | -56% | -26% | +7% | +237% |
| GVT&D.NS | 2014-03-24 → 2026-07-30 | 12.4 | 3 | 17% | +1118% | +130% | 33% | -92% | -5% | +114% | +165% |
| ARES | 2015-06-17 → 2025-03-10 | 9.7 | 4 | 32% | +969% | +81% | 25% | -44% | -14% | +85% | +20% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 63% | +931% | +291% | 58% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 5 | 51% | +914% | +704% | 90% | -83% | -1% | +157% | +24% |
| FTNT | 2012-04-09 → 2023-11-30 | 11.6 | 8 | 64% | +843% | +277% | 59% | -51% | -14% | +77% | +9% |
| HTHT | 2013-01-10 → 2019-10-31 | 6.8 | 4 | 71% | +824% | +609% | 88% | -49% | -8% | +451% | +6% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 48; median capture 27%, median share of time held 42%, median round trips 5, median re-buy price vs the previous exit +31.9% (100% of re-entries above the exit price), median worst stock drawdown in the span -55% vs median worst trade -16%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 54% | +9097% | +923% | 51% | -64% | -11% | +301% | +35% |
| 6857.T | 2012-06-29 → 2026-12-31 | 14.5 | 2 | 6% | +5138% | -10% | -3% | -59% | -16% | +7% | +5736% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 6 | 56% | +5097% | +2904% | 86% | -85% | -23% | +680% | +18% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 6 | 39% | +3634% | -42% | -15% | -66% | -17% | +13% | +50% |
| BAJFINANCE.NS | 2013-06-12 → 2023-11-24 | 10.5 | 8 | 40% | +3333% | +65% | 14% | -65% | -47% | +146% | +23% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 26% | +3131% | +43% | 10% | -48% | -12% | +74% | +95% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 11 | 42% | +2783% | +119% | 23% | -59% | -18% | +45% | +17% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 41% | +2351% | +49% | 12% | -69% | -27% | +86% | +14% |
| FTAI | 2019-11-05 → 2026-04-30 | 6.5 | 3 | 22% | +2244% | -30% | -11% | -73% | -34% | +46% | +1100% |
| FIX | 2020-10-13 → 2026-10-30 | 6.0 | 3 | 52% | +2145% | +450% | 55% | -46% | -9% | +147% | +125% |
| SMCI | 2015-04-20 → 2024-04-25 | 9.0 | 3 | 15% | +2025% | +432% | 55% | -69% | -20% | +159% | +121% |
| PERSISTENT.NS | 2013-02-25 → 2024-04-26 | 11.2 | 3 | 19% | +1695% | +49% | 14% | -56% | -8% | +46% | +287% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +94% | 23% | -77% | -20% | +74% | +22% |
| TSLA | 2014-02-13 → 2022-10-31 | 8.7 | 3 | 43% | +1610% | +352% | 53% | -61% | -5% | +322% | +100% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 59% | +1578% | +300% | 49% | -51% | -14% | +119% | +16% |
| XYZ | 2016-12-13 → 2021-11-30 | 5.0 | 4 | 67% | +1381% | +72% | 20% | -62% | -45% | +340% | +32% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 62% | +1331% | +5% | 2% | -48% | -14% | +15% | +70% |
| DXCM | 2013-11-13 → 2023-08-14 | 9.7 | 7 | 52% | +1275% | +357% | 58% | -58% | -16% | +113% | +28% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 7 | 51% | +1234% | +184% | 40% | -34% | -13% | +139% | +17% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 2 | 9% | +1218% | +13% | 5% | -58% | -9% | +23% | +1071% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 48% | +1178% | +180% | 40% | -48% | -23% | +105% | +27% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 60% | +1153% | +333% | 58% | -47% | -10% | +85% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 19% | +1130% | +16% | 6% | -56% | -4% | +14% | +237% |
| GVT&D.NS | 2014-03-24 → 2026-07-30 | 12.4 | 3 | 17% | +1118% | +130% | 33% | -92% | -5% | +114% | +165% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 45% | +986% | +38% | 13% | -51% | -19% | +83% | +20% |
| ARES | 2015-06-17 → 2025-03-10 | 9.7 | 4 | 32% | +969% | +81% | 25% | -44% | -14% | +85% | +20% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 41% | +914% | +444% | 73% | -83% | -1% | +91% | +36% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 7 | 70% | +856% | +149% | 40% | -37% | -21% | +180% | +26% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 49; median capture 28%, median share of time held 41%, median round trips 5, median re-buy price vs the previous exit +31.3% (100% of re-entries above the exit price), median worst stock drawdown in the span -55% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 53% | +9097% | +936% | 52% | -64% | -11% | +307% | +35% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 6 | 56% | +5097% | +2904% | 86% | -85% | -23% | +680% | +18% |
| 6857.T | 2012-06-29 → 2026-11-20 | 14.4 | 2 | 5% | +4658% | -18% | -5% | -59% | -16% | -2% | +5736% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 6 | 38% | +3634% | -39% | -14% | -66% | -16% | +13% | +50% |
| BAJFINANCE.NS | 2013-06-12 → 2023-11-24 | 10.5 | 8 | 39% | +3333% | +106% | 20% | -65% | -35% | +146% | +23% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 26% | +3131% | +43% | 10% | -48% | -12% | +74% | +95% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 12 | 41% | +2783% | +57% | 13% | -59% | -20% | +45% | +18% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 41% | +2351% | +49% | 12% | -69% | -27% | +86% | +14% |
| FTAI | 2019-11-05 → 2026-04-30 | 6.5 | 3 | 16% | +2244% | -45% | -19% | -73% | -42% | +46% | +1119% |
| SMCI | 2015-04-20 → 2024-04-25 | 9.0 | 3 | 15% | +2025% | +432% | 55% | -69% | -20% | +159% | +121% |
| FIX | 2020-10-13 → 2026-10-23 | 6.0 | 3 | 51% | +2014% | +418% | 54% | -46% | -9% | +145% | +125% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 39% | +1738% | +385% | 54% | -61% | -5% | +353% | +100% |
| PERSISTENT.NS | 2013-02-25 → 2024-04-26 | 11.2 | 3 | 19% | +1695% | +49% | 14% | -56% | -8% | +46% | +287% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +94% | 23% | -77% | -20% | +74% | +22% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 59% | +1578% | +300% | 49% | -51% | -14% | +119% | +16% |
| XYZ | 2016-12-13 → 2021-11-30 | 5.0 | 5 | 61% | +1381% | +35% | 11% | -62% | -45% | +317% | +30% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2023-08-14 | 9.7 | 7 | 52% | +1275% | +276% | 51% | -58% | -16% | +113% | +28% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 7 | 51% | +1234% | +184% | 40% | -34% | -13% | +139% | +17% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 2 | 9% | +1218% | +13% | 5% | -58% | -9% | +23% | +1071% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 48% | +1178% | +180% | 40% | -48% | -23% | +105% | +27% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 60% | +1153% | +333% | 58% | -47% | -10% | +85% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 19% | +1130% | +16% | 6% | -56% | -4% | +14% | +237% |
| GVT&D.NS | 2014-03-24 → 2026-07-30 | 12.4 | 3 | 17% | +1118% | +130% | 33% | -92% | -5% | +114% | +165% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 45% | +986% | +38% | 13% | -51% | -19% | +83% | +20% |
| ARES | 2015-06-17 → 2025-03-10 | 9.7 | 4 | 32% | +969% | +81% | 25% | -44% | -14% | +85% | +20% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 41% | +914% | +444% | 73% | -83% | -1% | +91% | +36% |
| CRDO | 2023-01-30 → 2026-09-08 | 3.6 | 3 | 26% | +891% | -44% | -25% | -62% | -41% | +27% | +441% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 49; median capture 37%, median share of time held 45%, median round trips 4, median re-buy price vs the previous exit +35.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -55% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 53% | +9097% | +936% | 52% | -64% | -11% | +307% | +35% |
| AXON | 2013-08-20 → 2025-09-08 | 12.1 | 13 | 41% | +6713% | +55% | 10% | -59% | -22% | +45% | +21% |
| NVDA | 2017-05-16 → 2026-11-05 | 9.5 | 6 | 38% | +5296% | +62% | 12% | -66% | -15% | +55% | +48% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 5 | 61% | +5097% | +3848% | 93% | -85% | -23% | +1115% | +11% |
| 6857.T | 2012-06-29 → 2026-11-20 | 14.4 | 3 | 6% | +4658% | -30% | -9% | -59% | -19% | +5% | +726% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| BAJFINANCE.NS | 2013-06-12 → 2023-11-24 | 10.5 | 7 | 51% | +3333% | +376% | 44% | -65% | -35% | +794% | +27% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 26% | +3131% | +43% | 10% | -48% | -12% | +74% | +95% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 40% | +2351% | +47% | 12% | -69% | -27% | +75% | +14% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| SMCI | 2015-04-20 → 2024-04-25 | 9.0 | 3 | 13% | +2025% | +417% | 54% | -69% | -22% | +159% | +125% |
| FIX | 2020-10-13 → 2026-10-23 | 6.0 | 3 | 51% | +2014% | +418% | 54% | -46% | -9% | +145% | +125% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 39% | +1738% | +385% | 54% | -61% | -5% | +353% | +100% |
| PERSISTENT.NS | 2013-02-25 → 2024-04-26 | 11.2 | 3 | 19% | +1695% | +49% | 14% | -56% | -8% | +46% | +287% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 10 | 53% | +1626% | +77% | 20% | -77% | -20% | +71% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +232% | 43% | -51% | -14% | +104% | +12% |
| XYZ | 2016-12-13 → 2021-11-30 | 5.0 | 4 | 57% | +1381% | +43% | 13% | -62% | -45% | +317% | +32% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2023-08-14 | 9.7 | 8 | 46% | +1275% | +335% | 56% | -58% | -16% | +108% | +27% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 7 | 51% | +1234% | +184% | 40% | -34% | -13% | +139% | +17% |
| HEI | 2013-01-30 → 2024-12-24 | 11.9 | 2 | 9% | +1218% | +13% | 5% | -58% | -9% | +23% | +1071% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 51% | +1178% | +172% | 39% | -48% | -23% | +98% | +27% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +319% | 57% | -47% | -10% | +81% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 19% | +1130% | +16% | 6% | -56% | -4% | +14% | +237% |
| GVT&D.NS | 2014-03-24 → 2026-07-30 | 12.4 | 2 | 17% | +1118% | +207% | 45% | -92% | +43% | +114% | +297% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 45% | +986% | +38% | 13% | -51% | -19% | +83% | +20% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 41% | +914% | +444% | 73% | -83% | -1% | +91% | +36% |
| CRDO | 2023-01-30 → 2026-09-08 | 3.6 | 3 | 26% | +891% | -44% | -25% | -62% | -41% | +27% | +441% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 64% | +856% | +95% | 30% | -37% | -21% | +50% | +29% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 23, 2013: 32, 2014: 36, 2015: 49, 2016: 44, 2017: 38, 2018: 43, 2019: 45, 2020: 45, 2021: 52, 2022: 64, 2023: 44, 2024: 64, 2025: 71, 2026: 61. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AXON | 2013-07-31 | 2026-06-30 | 83 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| MPWR | 2014-11-28 | 2026-12-31 | 82 | 2014, 2015, 2016, 2017, 2018, 2020, 2021, 2022, 2026 |
| ANET | 2017-07-31 | 2026-12-31 | 79 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| NVDA | 2017-04-28 | 2026-12-31 | 79 | 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026 |
| TDG | 2012-11-30 | 2025-10-31 | 73 | 2012, 2013, 2014, 2015, 2016, 2019, 2020, 2024, 2025 |
| SHOP.TO | 2017-12-29 | 2026-12-31 | 73 | 2017, 2018, 2019, 2020, 2021, 2022, 2025, 2026 |
| DXCM | 2014-02-28 | 2022-03-31 | 70 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| BAJFINANCE.NS | 2014-10-31 | 2020-05-29 | 68 | 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| AVGO | 2014-11-28 | 2026-12-31 | 67 | 2014, 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| AMZN | 2013-02-28 | 2021-05-31 | 64 | 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| GMAB.CO | 2014-01-31 | 2022-01-31 | 63 | 2014, 2015, 2016, 2017, 2018, 2020, 2021, 2022 |
| MELI | 2017-07-31 | 2024-12-31 | 62 | 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| 2382.HK | 2014-04-30 | 2021-11-30 | 61 | 2014, 2015, 2016, 2017, 2018, 2019, 2021 |
| ADBE | 2017-02-28 | 2021-11-30 | 58 | 2017, 2018, 2019, 2020, 2021 |
| 0700.HK | 2014-02-28 | 2019-01-31 | 58 | 2014, 2015, 2016, 2017, 2018, 2019 |
| VEEV | 2017-04-28 | 2022-01-31 | 58 | 2017, 2018, 2019, 2020, 2021, 2022 |
| META | 2014-12-31 | 2026-03-31 | 56 | 2014, 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| FTNT | 2012-11-30 | 2023-10-31 | 54 | 2012, 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| NVMI.TA | 2018-01-31 | 2026-08-31 | 53 | 2018, 2019, 2021, 2022, 2025, 2026 |
| SOLARINDS.NS | 2022-05-31 | 2026-07-31 | 51 | 2022, 2023, 2024, 2025, 2026 |
| NFLX | 2014-04-30 | 2020-01-31 | 50 | 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| URI | 2012-12-31 | 2025-02-28 | 49 | 2012, 2013, 2014, 2015, 2018, 2023, 2024, 2025 |
| TSLA | 2013-12-31 | 2022-12-30 | 49 | 2013, 2014, 2015, 2020, 2021, 2022 |
| CPRT | 2017-05-31 | 2021-05-31 | 49 | 2017, 2018, 2019, 2020, 2021 |
| PAGEIND.NS | 2014-08-29 | 2023-03-31 | 48 | 2014, 2015, 2016, 2017, 2018, 2019, 2022, 2023 |
| REGN | 2012-11-30 | 2024-02-29 | 48 | 2012, 2013, 2014, 2015, 2016, 2023, 2024 |
| NOW | 2015-04-30 | 2025-08-29 | 48 | 2015, 2018, 2019, 2020, 2021, 2022, 2025 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| NTRA | 2021-01-29 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| PANW | 2015-07-31 | 2025-05-30 | 44 | 2015, 2016, 2022, 2023, 2024, 2025 |
| SRF.NS | 2020-02-28 | 2023-09-29 | 44 | 2020, 2021, 2022, 2023 |
| SUZLON.NS | 2022-04-29 | 2025-11-28 | 44 | 2022, 2023, 2024, 2025 |
| FTAI | 2018-04-30 | 2026-10-30 | 43 | 2018, 2024, 2025, 2026 |
| VBL.NS | 2019-06-28 | 2025-04-30 | 42 | 2019, 2020, 2022, 2023, 2024, 2025 |
| TEAM | 2018-09-28 | 2022-01-31 | 41 | 2018, 2019, 2020, 2021, 2022 |
| INCY | 2014-04-30 | 2026-12-31 | 39 | 2014, 2015, 2016, 2017, 2026 |
| TRENT.NS | 2022-11-30 | 2025-12-31 | 38 | 2022, 2023, 2024, 2025 |
| BX | 2014-03-31 | 2023-03-31 | 38 | 2014, 2015, 2021, 2022, 2023 |
| TWLO | 2019-04-30 | 2022-04-29 | 37 | 2019, 2020, 2021, 2022 |
| KLAC | 2012-11-30 | 2022-12-30 | 37 | 2012, 2017, 2018, 2020, 2021, 2022 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 13, 2013: 22, 2014: 24, 2015: 35, 2016: 30, 2017: 26, 2018: 35, 2019: 31, 2020: 30, 2021: 41, 2022: 44, 2023: 20, 2024: 37, 2025: 48, 2026: 43. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-02-28 | 2022-03-31 | 70 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| AXON | 2014-11-28 | 2026-06-30 | 67 | 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| NVDA | 2017-07-31 | 2026-12-31 | 65 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| AMZN | 2013-02-28 | 2021-05-31 | 64 | 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| ANET | 2017-07-31 | 2026-12-31 | 63 | 2017, 2018, 2019, 2024, 2025, 2026 |
| SHOP.TO | 2018-10-31 | 2026-12-31 | 63 | 2018, 2019, 2020, 2021, 2022, 2025, 2026 |
| MELI | 2017-07-31 | 2024-12-31 | 62 | 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| 2382.HK | 2014-04-30 | 2021-11-30 | 61 | 2014, 2015, 2016, 2017, 2018, 2019, 2021 |
| AVGO | 2015-04-30 | 2026-12-31 | 56 | 2015, 2016, 2017, 2018, 2025, 2026 |
| VEEV | 2017-06-30 | 2022-01-31 | 56 | 2017, 2018, 2019, 2020, 2021, 2022 |
| NFLX | 2014-04-30 | 2020-01-31 | 50 | 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| FTNT | 2015-11-30 | 2023-10-31 | 49 | 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| TSLA | 2013-12-31 | 2022-12-30 | 49 | 2013, 2014, 2015, 2020, 2021, 2022 |
| TDG | 2012-11-30 | 2025-10-31 | 48 | 2012, 2013, 2014, 2015, 2016, 2025 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| NOW | 2018-09-28 | 2025-08-29 | 45 | 2018, 2019, 2020, 2021, 2022, 2025 |
| MPWR | 2015-12-31 | 2022-11-30 | 44 | 2015, 2016, 2017, 2021, 2022 |
| 0700.HK | 2015-04-30 | 2019-01-31 | 44 | 2015, 2016, 2017, 2018, 2019 |
| NTRA | 2021-01-29 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| FTAI | 2018-04-30 | 2026-10-30 | 43 | 2018, 2024, 2025, 2026 |
| ADBE | 2018-03-30 | 2021-07-30 | 41 | 2018, 2019, 2020, 2021 |
| REGN | 2012-12-31 | 2016-03-31 | 40 | 2012, 2013, 2014, 2015, 2016 |
| INCY | 2014-04-30 | 2026-12-31 | 39 | 2014, 2015, 2016, 2017, 2026 |
| TEAM | 2018-12-31 | 2022-01-31 | 38 | 2018, 2019, 2020, 2021, 2022 |
| TWLO | 2019-04-30 | 2022-04-29 | 37 | 2019, 2020, 2021, 2022 |
| VBL.NS | 2019-11-29 | 2025-04-30 | 37 | 2019, 2020, 2022, 2023, 2024, 2025 |
| XYZ | 2018-10-31 | 2022-04-29 | 36 | 2018, 2019, 2020, 2021, 2022 |
| TRENT.NS | 2023-01-31 | 2025-12-31 | 36 | 2023, 2024, 2025 |
| SMCI | 2015-02-27 | 2025-10-31 | 34 | 2015, 2016, 2024, 2025 |
| HTHT | 2016-12-30 | 2019-09-30 | 34 | 2016, 2017, 2018, 2019 |
| MAXHEALTH.NS | 2023-04-28 | 2025-12-31 | 33 | 2023, 2024, 2025 |
| PERSISTENT.NS | 2023-03-31 | 2025-10-31 | 32 | 2023, 2024, 2025 |
| CPRT | 2017-07-31 | 2020-11-30 | 32 | 2017, 2018, 2019, 2020 |
| DIXON.NS | 2021-11-30 | 2026-03-31 | 32 | 2021, 2022, 2023, 2024, 2025, 2026 |
| GMAB.CO | 2015-03-31 | 2021-10-29 | 32 | 2015, 2016, 2017, 2018, 2020, 2021 |
| ILMN | 2014-04-30 | 2019-09-30 | 31 | 2014, 2015, 2016, 2019 |
| POLYCAB.NS | 2022-11-30 | 2025-04-30 | 30 | 2022, 2023, 2024, 2025 |
| ULTA | 2012-11-30 | 2017-09-29 | 29 | 2012, 2013, 2016, 2017 |
| BSE.NS | 2024-08-30 | 2026-12-31 | 29 | 2024, 2025, 2026 |
| CNC | 2012-11-30 | 2016-12-30 | 29 | 2012, 2013, 2015, 2016 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 11, 2013: 16, 2014: 20, 2015: 21, 2016: 21, 2017: 18, 2018: 21, 2019: 15, 2020: 16, 2021: 16, 2022: 19, 2023: 15, 2024: 18, 2025: 19, 2026: 16. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-02-28 | 2021-02-26 | 46 | 2014, 2015, 2016, 2019, 2020, 2021 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 39 | 2014, 2016, 2017, 2018 |
| TSLA | 2013-12-31 | 2022-09-30 | 38 | 2013, 2014, 2015, 2020, 2021, 2022 |
| SHOP.TO | 2018-10-31 | 2021-11-30 | 38 | 2018, 2019, 2020, 2021 |
| NVDA | 2017-07-31 | 2025-10-31 | 38 | 2017, 2018, 2021, 2022, 2024, 2025 |
| FIX | 2023-03-31 | 2026-12-31 | 37 | 2023, 2024, 2025, 2026 |
| VEEV | 2017-06-30 | 2020-11-30 | 34 | 2017, 2018, 2019, 2020 |
| AVGO | 2015-04-30 | 2017-10-31 | 28 | 2015, 2016, 2017 |
| HTHT | 2016-12-30 | 2019-03-29 | 27 | 2016, 2017, 2018, 2019 |
| NFLX | 2014-04-30 | 2019-04-30 | 26 | 2014, 2015, 2016, 2017, 2018, 2019 |
| FTAI | 2024-01-31 | 2026-03-31 | 25 | 2024, 2025, 2026 |
| PLTR | 2024-10-31 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| MELI | 2017-07-31 | 2021-03-31 | 23 | 2017, 2018, 2019, 2020, 2021 |
| ULTA | 2012-11-30 | 2017-05-31 | 23 | 2012, 2013, 2016, 2017 |
| AXON | 2014-12-31 | 2025-06-30 | 23 | 2014, 2015, 2019, 2020, 2024, 2025 |
| REGN | 2012-12-31 | 2015-12-31 | 22 | 2012, 2013, 2014, 2015 |
| TRENT.NS | 2023-02-28 | 2025-01-31 | 22 | 2023, 2024, 2025 |
| VBL.NS | 2022-10-31 | 2024-07-31 | 22 | 2022, 2023, 2024 |
| TWLO | 2019-04-30 | 2020-12-31 | 21 | 2019, 2020 |
| ANET | 2017-08-31 | 2024-09-30 | 21 | 2017, 2018, 2024 |
| NOW | 2018-09-28 | 2020-10-30 | 20 | 2018, 2019, 2020 |
| TIINDIA.NS | 2022-04-29 | 2023-10-31 | 19 | 2022, 2023 |
| TDG | 2012-11-30 | 2016-06-30 | 19 | 2012, 2013, 2014, 2016 |
| TEAM | 2018-12-31 | 2020-06-30 | 19 | 2018, 2019, 2020 |
| SOLARINDS.NS | 2022-11-30 | 2024-04-30 | 18 | 2022, 2023, 2024 |
| INCY | 2014-08-29 | 2016-06-30 | 17 | 2014, 2015, 2016 |
| CRDO | 2025-06-30 | 2026-10-30 | 17 | 2025, 2026 |
| DIXON.NS | 2021-11-30 | 2025-04-30 | 17 | 2021, 2022, 2024, 2025 |
| AMZN | 2016-04-29 | 2018-09-28 | 17 | 2016, 2017, 2018 |
| SRF.NS | 2022-01-31 | 2023-05-31 | 17 | 2022, 2023 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| XYZ | 2018-10-31 | 2021-10-29 | 16 | 2018, 2019, 2021 |
| INSM | 2025-02-28 | 2026-11-30 | 16 | 2025, 2026 |
| CNC | 2012-11-30 | 2016-07-29 | 16 | 2012, 2015, 2016 |
| ILMN | 2014-04-30 | 2015-09-30 | 16 | 2014, 2015 |
| GMAB.CO | 2015-03-31 | 2017-09-29 | 16 | 2015, 2016, 2017 |
| MPWR | 2015-12-31 | 2017-06-30 | 15 | 2015, 2016, 2017 |
| LAURUSLABS.NS | 2021-03-31 | 2022-05-31 | 15 | 2021, 2022 |
| BSE.NS | 2024-08-30 | 2026-01-30 | 15 | 2024, 2025, 2026 |
| TFII.TO | 2012-12-31 | 2023-02-28 | 15 | 2012, 2013, 2022, 2023 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 11, 2013: 16, 2014: 20, 2015: 21, 2016: 21, 2017: 18, 2018: 21, 2019: 15, 2020: 16, 2021: 16, 2022: 19, 2023: 15, 2024: 18, 2025: 19, 2026: 16. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-02-28 | 2021-02-26 | 46 | 2014, 2015, 2016, 2019, 2020, 2021 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 39 | 2014, 2016, 2017, 2018 |
| TSLA | 2013-12-31 | 2022-09-30 | 38 | 2013, 2014, 2015, 2020, 2021, 2022 |
| SHOP.TO | 2018-10-31 | 2021-11-30 | 38 | 2018, 2019, 2020, 2021 |
| NVDA | 2017-07-31 | 2025-10-31 | 38 | 2017, 2018, 2021, 2022, 2024, 2025 |
| FIX | 2023-03-31 | 2026-12-31 | 37 | 2023, 2024, 2025, 2026 |
| VEEV | 2017-06-30 | 2020-11-30 | 34 | 2017, 2018, 2019, 2020 |
| AVGO | 2015-04-30 | 2017-10-31 | 28 | 2015, 2016, 2017 |
| HTHT | 2016-12-30 | 2019-03-29 | 27 | 2016, 2017, 2018, 2019 |
| NFLX | 2014-04-30 | 2019-04-30 | 26 | 2014, 2015, 2016, 2017, 2018, 2019 |
| FTAI | 2024-01-31 | 2026-03-31 | 25 | 2024, 2025, 2026 |
| PLTR | 2024-10-31 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| MELI | 2017-07-31 | 2021-03-31 | 23 | 2017, 2018, 2019, 2020, 2021 |
| ULTA | 2012-11-30 | 2017-05-31 | 23 | 2012, 2013, 2016, 2017 |
| AXON | 2014-12-31 | 2025-06-30 | 23 | 2014, 2015, 2019, 2020, 2024, 2025 |
| REGN | 2012-12-31 | 2015-12-31 | 22 | 2012, 2013, 2014, 2015 |
| TRENT.NS | 2023-02-28 | 2025-01-31 | 22 | 2023, 2024, 2025 |
| VBL.NS | 2022-10-31 | 2024-07-31 | 22 | 2022, 2023, 2024 |
| TWLO | 2019-04-30 | 2020-12-31 | 21 | 2019, 2020 |
| ANET | 2017-08-31 | 2024-09-30 | 21 | 2017, 2018, 2024 |
| NOW | 2018-09-28 | 2020-10-30 | 20 | 2018, 2019, 2020 |
| TIINDIA.NS | 2022-04-29 | 2023-10-31 | 19 | 2022, 2023 |
| TDG | 2012-11-30 | 2016-06-30 | 19 | 2012, 2013, 2014, 2016 |
| TEAM | 2018-12-31 | 2020-06-30 | 19 | 2018, 2019, 2020 |
| SOLARINDS.NS | 2022-11-30 | 2024-04-30 | 18 | 2022, 2023, 2024 |
| INCY | 2014-08-29 | 2016-06-30 | 17 | 2014, 2015, 2016 |
| CRDO | 2025-06-30 | 2026-10-30 | 17 | 2025, 2026 |
| DIXON.NS | 2021-11-30 | 2025-04-30 | 17 | 2021, 2022, 2024, 2025 |
| AMZN | 2016-04-29 | 2018-09-28 | 17 | 2016, 2017, 2018 |
| SRF.NS | 2022-01-31 | 2023-05-31 | 17 | 2022, 2023 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| XYZ | 2018-10-31 | 2021-10-29 | 16 | 2018, 2019, 2021 |
| INSM | 2025-02-28 | 2026-11-30 | 16 | 2025, 2026 |
| CNC | 2012-11-30 | 2016-07-29 | 16 | 2012, 2015, 2016 |
| ILMN | 2014-04-30 | 2015-09-30 | 16 | 2014, 2015 |
| GMAB.CO | 2015-03-31 | 2017-09-29 | 16 | 2015, 2016, 2017 |
| MPWR | 2015-12-31 | 2017-06-30 | 15 | 2015, 2016, 2017 |
| LAURUSLABS.NS | 2021-03-31 | 2022-05-31 | 15 | 2021, 2022 |
| BSE.NS | 2024-08-30 | 2026-01-30 | 15 | 2024, 2025, 2026 |
| TFII.TO | 2012-12-31 | 2023-02-28 | 15 | 2012, 2013, 2022, 2023 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 10, 2013: 20, 2014: 19, 2015: 19, 2016: 20, 2017: 19, 2018: 18, 2019: 17, 2020: 19, 2021: 20, 2022: 26, 2023: 19, 2024: 20, 2025: 17, 2026: 16. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| SHOP.TO | 2017-12-29 | 2021-11-30 | 48 | 2017, 2018, 2019, 2020, 2021 |
| NVDA | 2017-04-28 | 2025-01-31 | 41 | 2017, 2018, 2021, 2022, 2024, 2025 |
| BAJFINANCE.NS | 2015-06-30 | 2020-02-28 | 40 | 2015, 2016, 2017, 2018, 2019, 2020 |
| DXCM | 2014-02-28 | 2021-02-26 | 38 | 2014, 2015, 2016, 2019, 2020, 2021 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 36 | 2014, 2016, 2017, 2018 |
| TSLA | 2013-12-31 | 2022-07-29 | 36 | 2013, 2014, 2015, 2020, 2021, 2022 |
| GMAB.CO | 2014-01-31 | 2017-07-31 | 35 | 2014, 2015, 2016, 2017 |
| FIX | 2023-04-28 | 2026-12-31 | 29 | 2023, 2024, 2025, 2026 |
| VEEV | 2017-04-28 | 2020-10-30 | 28 | 2017, 2018, 2019, 2020 |
| SUZLON.NS | 2022-04-29 | 2025-05-30 | 27 | 2022, 2023, 2024, 2025 |
| HTHT | 2016-12-30 | 2019-03-29 | 26 | 2016, 2017, 2018, 2019 |
| AVGO | 2014-11-28 | 2017-03-31 | 25 | 2014, 2015, 2016, 2017 |
| PLTR | 2024-10-31 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| AXON | 2013-07-31 | 2020-01-31 | 24 | 2013, 2014, 2015, 2019, 2020 |
| ANET | 2017-08-31 | 2023-09-29 | 23 | 2017, 2018, 2022, 2023 |
| TEAM | 2018-09-28 | 2020-06-30 | 22 | 2018, 2019, 2020 |
| NFLX | 2014-04-30 | 2019-04-30 | 21 | 2014, 2016, 2017, 2018, 2019 |
| FTAI | 2024-01-31 | 2026-02-27 | 21 | 2024, 2025, 2026 |
| GILD | 2013-03-29 | 2014-10-31 | 20 | 2013, 2014 |
| APP | 2024-12-31 | 2026-07-31 | 20 | 2024, 2025, 2026 |
| TWLO | 2019-04-30 | 2020-11-30 | 20 | 2019, 2020 |
| VBL.NS | 2022-10-31 | 2024-06-28 | 20 | 2022, 2023, 2024 |
| CRDO | 2025-02-28 | 2026-10-30 | 19 | 2025, 2026 |
| TIINDIA.NS | 2022-02-28 | 2023-09-29 | 19 | 2022, 2023 |
| MELI | 2017-07-31 | 2021-01-29 | 19 | 2017, 2018, 2019, 2020, 2021 |
| CGPOWER.NS | 2022-07-29 | 2023-12-29 | 18 | 2022, 2023 |
| SOLARINDS.NS | 2022-05-31 | 2024-01-31 | 18 | 2022, 2023, 2024 |
| BSE.NS | 2024-04-30 | 2025-08-29 | 17 | 2024, 2025 |
| 6857.T | 2020-01-31 | 2026-12-31 | 17 | 2020, 2021, 2025, 2026 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| REGN | 2012-11-30 | 2014-03-31 | 17 | 2012, 2013, 2014 |
| URI | 2012-12-31 | 2014-10-31 | 16 | 2012, 2013, 2014 |
| 000660.KS | 2018-03-30 | 2026-12-31 | 16 | 2018, 2026 |
| LAURUSLABS.NS | 2021-03-31 | 2022-05-31 | 15 | 2021, 2022 |
| SE | 2020-12-31 | 2022-01-31 | 14 | 2020, 2021, 2022 |
| AMZN | 2016-04-29 | 2017-05-31 | 14 | 2016, 2017 |
| XYZ | 2018-10-31 | 2021-10-29 | 14 | 2018, 2019, 2021 |
| TRENT.NS | 2023-11-30 | 2024-12-31 | 14 | 2023, 2024 |
| CVNA | 2020-08-31 | 2021-08-31 | 13 | 2020, 2021 |
| OKTA | 2019-11-29 | 2020-11-30 | 13 | 2019, 2020 |

**Stock-level V-shape channel** (the storm rule's credit gate — HY OAS +1.5 points since the index peak, then 5% under its 1-month high — with each stock's own confirmation, stop and exit; a fall of 25%+ from the stock's own peak; one trade per stock per episode). Leverage variants: 1x all; 2x on the list's quality top quartile; 2x all; 3x top quartile; 3x top quartile + 2x rest; stop-sized (3x if the stop is within 5%, else 2x).

Episodes for G15.Q75.G67 (names on the list at entry; returns unlevered, per trade):

| Episode (index peak) | Trades | via third / double bottom | Median fall | Median stop gap | Win rate | Avg return | Median return | Stopped | Exit at peak | Kept on at 1x after | Top-quartile names | Median days |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018-08-29 | 18 | 12 / 6 | 41% | 6.9% | 61% | +15.1% | +15.9% | 7 | 10 | 7 | 2 | 70 |
| 2020-02-19 | 31 | 22 / 9 | 39% | 8.0% | 65% | +21.3% | +22.4% | 11 | 20 | 11 | 9 | 22 |
| 2025-02-19 | 36 | 27 / 9 | 40% | 3.9% | 44% | +16.9% | -1.7% | 20 | 15 | 13 | 8 | 30 |

The trades, G15.Q75.G67 (multiplier under '2x top-quartile'):

| Episode | Ticker | Stock peak (date) | Low (date) | Fall | Via | Entry (date, price) | Stop gap | Exit (date, price) | Reason | Return | Top quartile | Mult |
|---|---|---|---|---:|---|---|---:|---|---|---:|---|---:|
| 2018-08-29 | ZS | 47.26 (2018-08-27) | 32.25 (2018-11-20) | 32% | third | 2019-01-04, 41.77 | 10.8% | 2019-01-31, 48.37 | peak | +15.8% |  | 1x |
| 2018-08-29 | PANW | 38.54 (2018-08-29) | 27.24 (2018-11-19) | 29% | db | 2019-01-04, 30.73 | 7.8% | 2019-02-25, 38.98 | peak | +26.8% |  | 1x |
| 2018-08-29 | BAJFINANCE.NS | 4.10 (2018-08-29) | 2.60 (2018-10-08) | 37% | third | 2019-01-04, 3.55 | 12.8% | 2019-03-18, 4.12 | peak | +15.9% |  | 1x |
| 2018-08-29 | GMAB.CO | 235.06 (2017-09-08) | 121.07 (2018-10-25) | 48% | third | 2019-01-07, 167.25 | 4.9% | 2019-01-15, 158.86 | stop | -5.0% |  | 1x |
| 2018-08-29 | MPWR | 139.97 (2018-08-29) | 97.79 (2018-10-24) | 30% | db | 2019-01-07, 109.23 | 8.4% | 2019-04-10, 140.51 | peak | +28.6% |  | 1x |
| 2018-08-29 | AMZN | 99.90 (2018-08-29) | 67.20 (2018-12-24) | 33% | third | 2019-01-07, 81.48 | 4.1% | 2019-07-10, 100.87 | peak | +23.8% |  | 1x |
| 2018-08-29 | NFLX | 41.90 (2018-07-09) | 23.39 (2018-12-24) | 44% | third | 2019-01-07, 31.53 | 6.3% | 2019-08-23, 29.14 | stop | -7.6% |  | 1x |
| 2018-08-29 | XYZ | 85.70 (2018-08-29) | 50.72 (2018-12-24) | 41% | db | 2019-01-07, 60.72 | 13.7% | 2020-01-07, 64.59 | time | +6.4% |  | 1x |
| 2018-08-29 | SHRIRAMFIN.NS | 4.21 (2018-04-13) | 2.19 (2018-10-08) | 48% | third | 2019-01-08, 2.95 | 2.8% | 2019-01-17, 2.78 | stop | -5.7% | yes | 2x |
| 2018-08-29 | MCHP | 43.78 (2018-06-06) | 26.09 (2018-10-24) | 40% | third | 2019-01-10, 32.77 | 2.4% | 2019-01-14, 31.76 | stop | -3.1% |  | 1x |
| 2018-08-29 | 0700.HK | 53.12 (2018-01-23) | 28.20 (2018-10-30) | 47% | third | 2019-01-10, 36.82 | 0.8% | 2019-01-14, 36.00 | stop | -2.2% |  | 1x |
| 2018-08-29 | SRF.NS | 6.96 (2018-05-01) | 4.38 (2018-10-08) | 37% | third | 2019-01-18, 5.67 | 7.5% | 2019-03-26, 6.97 | peak | +23.0% |  | 1x |
| 2018-08-29 | P | 26.56 (2018-08-24) | 14.80 (2018-12-24) | 44% | db | 2019-01-18, 17.77 | 13.2% | 2019-06-27, 15.35 | stop | -13.6% |  | 1x |
| 2018-08-29 | CVNA | 12.61 (2018-08-29) | 5.97 (2018-12-21) | 53% | db | 2019-01-24, 7.68 | 21.4% | 2019-04-11, 12.71 | peak | +65.5% |  | 1x |
| 2018-08-29 | 000660.KS | 78.79 (2018-05-23) | 46.13 (2018-12-20) | 41% | db | 2019-01-24, 57.06 | 17.9% | 2020-01-13, 79.97 | peak | +40.1% | yes | 2x |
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
| 2020-02-19 | TRENT.NS | 10.76 (2020-02-19) | 5.25 (2020-03-24) | 51% | db | 2020-06-01, 6.69 | 20.7% | 2021-02-19, 10.88 | peak | +62.8% |  | 1x |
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
| 2025-02-19 | NVDA | 148.80 (2025-01-06) | 93.92 (2025-04-04) | 37% | db | 2025-04-25, 110.55 | 12.7% | 2025-06-25, 153.69 | peak | +39.0% | yes | 2x |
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
| 2025-02-19 | TRENT.NS | 97.90 (2024-10-11) | 53.34 (2025-04-09) | 46% | third | 2025-06-24, 70.14 | 2.8% | 2025-07-07, 64.22 | stop | -8.4% |  | 1x |

## 5. Named compounders: when did the system first flag them?

| Ticker | Obvious from | First month-end in score top quintile | First score top quintile ∩ buy state | Price gain from that flag to the later high |
|---|---:|---|---|---:|
| NVDA | 2016 | 2016-11-30 | 2016-11-30 | +10461% |
| AMD | 2018 | 2018-02-28 | 2018-07-31 | +3443% |
| AVGO | 2016 | 2011-12-30 | 2012-02-29 | +17842% |
| ANET | 2017 | 2015-03-31 | 2015-08-31 | +4921% |
| NFLX | 2015 | 2011-12-30 | 2013-10-31 | +2807% |
| TSLA | 2020 | 2014-05-30 | 2014-06-30 | +2961% |
| SMCI | 2023 | 2014-04-30 | 2014-05-30 | +5426% |
| PLTR | 2024 | 2023-05-31 | 2023-05-31 | +1347% |
| CRDO | 2025 | 2022-11-30 | 2025-06-30 | +227% |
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
| ORLY | 2015 | 2012-02-29 | 2012-03-30 | +1670% |
| MA | 2015 | 2011-12-30 | 2011-12-30 | +1903% |
| ADBE | 2016 | 2012-01-31 | 2012-01-31 | +2124% |
| ISRG | 2018 | 2011-12-30 | 2011-12-30 | +1087% |
| MSFT | 2016 | 2013-10-31 | 2013-10-31 | +1818% |

## 6. Data coverage

- FMP symbols requested: 804; with income statements: 803; with ≥ 40 quarters (10y): 694; median first quarter: 2000-03-31; median earnings rows: 104
- Tickers with usable quarters: 803; median quarters per ticker: 105; earliest usable quarter overall: 1985-01-31

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
