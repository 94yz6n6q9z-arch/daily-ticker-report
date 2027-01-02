# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-02 07:14 UTC · 229 month-ends 2007-12-31 → 2026-12-31 · 700 tickers with prices · 721 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8906 | +0.7% | +2.2% | +4.6% | +9.4% | 53% | +21.2% | +1.3% |
| 2 | 9150 | +0.5% | +1.3% | +2.6% | +5.5% | 54% | +17.4% | -2.5% |
| 3 | 9182 | +0.4% | +1.0% | +2.2% | +4.4% | 53% | +16.3% | -3.6% |
| 4 | 9295 | +0.4% | +1.3% | +2.5% | +5.3% | 55% | +17.1% | -2.8% |
| 5 | 9220 | +0.6% | +1.8% | +3.1% | +6.5% | 56% | +18.3% | -1.5% |
| 6 | 9162 | +0.6% | +1.8% | +3.7% | +7.6% | 57% | +19.4% | -0.5% |
| 7 | 9171 | +0.6% | +1.9% | +4.1% | +8.8% | 58% | +20.7% | +0.7% |
| 8 | 9093 | +0.8% | +2.4% | +4.7% | +9.0% | 56% | +20.9% | +1.0% |
| 9 | 9017 | +0.7% | +2.1% | +4.8% | +10.1% | 58% | +22.0% | +2.0% |
| 10 | 8768 | +1.0% | +3.3% | +6.9% | +14.2% | 58% | +26.1% | +6.2% |

Top decile minus bottom decile, 12M excess return: **+4.9 pp**; rank correlation of decile vs 12M excess: **0.62**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 85373 | 14.2% | 3.4% | 5.2% |
| Score decile 10 | 8216 | 22.7% | 6.7% | 8.1% |
| Score decile 1 | 8366 | 16.2% | 5.0% | 6.0% |
| Score top quintile ∩ buy state | 6531 | 20.0% | 5.4% | 6.5% |
| Score top decile ∩ buy state | 3438 | 22.0% | 7.0% | 7.9% |
| Financials lane top decile ∩ buy state | 527 | 10.1% | 0.8% | 4.9% |
| Current gates proxy | 10351 | 16.8% | 4.9% | 9.3% |
| Inflection (buy state + accelerating growth) | 11858 | 16.2% | 4.2% | 5.2% |
| Score top quintile ∩ buy state OR Inflection | 14627 | 16.3% | 4.0% | 5.1% |
| Buy state, any score (all tickers) | 35868 | 13.2% | 3.2% | 4.9% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +17.0% / 63% (n=5058)
- 2020–22: +3.0% / 48% (n=1498)
- 2023–26: +16.0% / 55% (n=1660)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 45580 | +0.9% / +0.4% | 52% | +2.6% / +1.3% | 54% | +9.5% / +3.4% | 55% | +0.2% | +1.2% |
| Caution | 23184 | +0.4% / +0.2% | 51% | +1.1% / +0.4% | 52% | +4.6% / +0.9% | 52% | -0.1% | -1.7% |
| Ignition | 9 | +2.2% / -2.4% | 44% | +14.7% / -3.3% | 44% | +27.7% / +4.6% | 56% | +1.8% | +23.2% |
| Pullback-buy | 206 | -0.0% / -1.1% | 46% | -0.3% / -0.8% | 48% | +5.2% / +1.3% | 52% | -0.4% | -1.0% |
| Breakout | 4494 | +0.3% / +0.1% | 51% | +1.1% / +0.2% | 50% | +7.0% / +2.2% | 54% | -0.1% | +1.4% |
| Confirmed trend | 33457 | +0.5% / +0.1% | 51% | +1.4% / +0.5% | 52% | +7.4% / +2.7% | 54% | +0.1% | +1.8% |
| Base | 35282 | +0.2% / +0.1% | 51% | +0.8% / +0.3% | 51% | +3.4% / +1.0% | 52% | -0.2% | -2.2% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 4853 | +1.2% | +3.7% | +14.8% | 61% |
| Caution | 2778 | +0.6% | +2.1% | +10.3% | 56% |
| Pullback-buy | 52 | +2.9% | +4.1% | +8.3% | 64% |
| Breakout | 827 | +0.6% | +1.2% | +10.4% | 54% |
| Confirmed trend | 5963 | +0.9% | +2.8% | +12.8% | 58% |
| Base | 3367 | +0.7% | +1.9% | +9.2% | 58% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2007-12-31 → 2026-11-30 (228 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +11.3% | +24.1% | 0.56 | -37.0% | 50% | 3 |
| Financials lane: top quintile ∩ Buy state | +11.5% | +17.9% | 0.70 | -24.4% | 54% | 5 |
| Score top decile | +21.6% | +21.1% | 1.04 | -45.5% | 65% | 38 |
| Score top quintile ∩ Buy state | +20.2% | +20.3% | 1.01 | -43.6% | 63% | 31 |
| Score top decile ∩ Buy state | +23.0% | +22.1% | 1.06 | -49.6% | 65% | 16 |
| Score top decile ∩ Confirmed trend | +23.9% | +22.6% | 1.07 | -49.7% | 65% | 14 |
| Buy state only (all tickers) | +15.0% | +15.7% | 0.97 | -43.2% | 66% | 167 |
| Inflection (buy state + accelerating growth) | +16.2% | +18.1% | 0.93 | -49.3% | 61% | 55 |
| Score top quintile ∩ Buy state OR Inflection | +16.4% | +17.8% | 0.95 | -48.6% | 63% | 67 |
| Current gates proxy (beat≥2Q, rev≥20%) | +21.6% | +21.8% | 1.01 | -55.6% | 64% | 50 |
| 12-1 momentum top decile (all) | +22.1% | +22.0% | 1.02 | -52.6% | 68% | 62 |
| Scored universe (equal weight) | +17.1% | +17.4% | 1.00 | -44.2% | 68% | 397 |
| All tickers (equal weight) | +15.5% | +17.3% | 0.93 | -46.6% | 68% | 621 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +25.5% | +19.8% | 1.25 | -27.8% | 60% | 16 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +26.7% | +20.4% | 1.27 | -28.9% | 60% | 14 |
| Score top decile + NDX storm-warning regime | +22.9% | +18.2% | 1.23 | -21.9% | 59% | 38 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +19.4% | +15.9% | 1.20 | -18.6% | 56% | 55 |
| Scored universe (equal weight) + NDX storm-warning regime | +17.8% | +14.0% | 1.25 | -18.3% | 61% | 397 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +26.0% | +19.8% | 1.27 | -25.1% | 61% | 16 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +27.2% | +20.3% | 1.30 | -26.2% | 61% | 14 |
| Score top decile + NDX storm-warning, all-or-nothing | +23.3% | +18.2% | 1.25 | -21.9% | 59% | 38 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +19.4% | +16.1% | 1.19 | -20.5% | 57% | 55 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +17.9% | +14.3% | 1.23 | -22.8% | 61% | 397 |
| S&P 500 | +8.7% | +15.6% | 0.62 | -47.5% | 63% |  |
| S&P 500 + NDX storm-warning regime | +11.0% | +12.7% | 0.89 | -19.1% | 57% |  |
| MSCI ACWI (ETF) | +8.1% | +16.5% | 0.55 | -51.7% | 62% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **1364** across 555 tickers (1018 episodes in names with fundamentals). Median gain 184%, median length 632 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 1364 | 91% | **74%** | 41% | 43% |
| Technical buy state (any) | with fundamentals | 1018 | 93% | **75%** | 41% | 44% |
| Score top quintile | with fundamentals | 1018 | 53% | **43%** | 34% |  |
| Score top quintile ∩ buy state | with fundamentals | 1018 | 45% | **32%** | 18% | 33% |
| Current gates proxy | with fundamentals | 1018 | 43% | **28%** | 19% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 1018 | 79% | **57%** | 30% | 37% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 1018 | 82% | **61%** | 33% | 39% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=1331): median drawdown from peak when the state first turned Caution/Exit **-18%**; median worst drawdown in the 12 months after the peak -38%; episodes with no Caution/Exit within the sample: 2%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2008 | 171 | 25% | 42% | 47% | 61% |
| 2009 | 79 | 19% | 44% | 48% | 56% |
| 2010 | 19 | 47% | 53% | 58% | 63% |
| 2011 | 23 | 26% | 74% | 74% | 83% |
| 2012 | 47 | 38% | 77% | 77% | 91% |
| 2013 | 16 | 75% | 81% | 88% | 100% |
| 2014 | 10 | 40% | 60% | 70% | 100% |
| 2015 | 14 | 64% | 93% | 93% | 100% |
| 2016 | 53 | 45% | 77% | 79% | 92% |
| 2017 | 20 | 60% | 75% | 80% | 90% |
| 2018 | 21 | 71% | 100% | 100% | 100% |
| 2019 | 35 | 66% | 71% | 83% | 89% |
| 2020 | 245 | 17% | 52% | 54% | 75% |
| 2021 | 5 | 0% | 0% | 0% | 0% |
| 2022 | 76 | 53% | 62% | 68% | 75% |
| 2023 | 59 | 39% | 75% | 76% | 88% |
| 2024 | 41 | 44% | 63% | 73% | 83% |
| 2025 | 70 | 17% | 49% | 51% | 79% |
| 2026 | 14 | 0% | 0% | 0% | 0% |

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
| REGN | 2009-02-27 | 2015-08-05 | +4057% | 2010-01-29 | 52% | 2009-07-31 | 66% | yes | -21% |
| VRT | 2022-06-13 | 2026-05-14 | +3915% | 2023-10-31 | 22% | 2023-04-28 | 62% | yes | -36% |
| GMAB.CO | 2011-09-13 | 2017-09-08 | +3615% | 2014-02-28 | 12% | 2012-08-31 | 47% | yes | -14% |
| APP | 2022-09-21 | 2025-12-22 | +3370% | 2024-02-29 | 33% | 2023-07-31 | 66% | yes | -36% |
| CVNA | 2017-04-28 | 2021-08-10 | +3234% | – |  | 2018-04-30 | 41% | yes | -18% |
| SE | 2018-03-14 | 2021-10-19 | +3191% | 2019-08-30 | 33% | 2019-02-28 | 50% | yes | -22% |
| 000660.KS | 2023-03-15 | 2026-06-22 | +3132% | 2025-06-30 | 25% | 2023-10-31 | 69% | yes | -37% |
| CRDO | 2022-05-10 | 2026-06-22 | +3111% | 2025-06-30 | 7% | 2023-01-31 | 53% | yes | -32% |
| RKLB | 2023-10-11 | 2026-05-27 | +3010% | 2025-12-31 | 4% | 2024-09-30 | 48% | yes | -32% |
| CSU.TO | 2008-10-27 | 2015-07-29 | +2944% | 2009-06-30 | 60% | 2010-05-31 | 42% | yes | -10% |
| 2382.HK | 2013-11-08 | 2018-06-12 | +2650% | 2014-06-30 | 57% | 2014-06-30 | 57% | yes | -25% |
| LITE | 2023-11-27 | 2026-10-06 | +2535% | 2026-09-30 | 1% | 2024-07-31 | 82% | yes | -26% |
| BE | 2023-12-11 | 2026-06-22 | +2460% | 2025-10-31 | 7% | 2025-10-31 | 7% | yes | -40% |
| ARGX.BR | 2016-12-22 | 2021-02-11 | +2362% | – |  | 2020-07-31 | 3% | no | -27% |
| URI | 2008-11-19 | 2014-11-25 | +2309% | 2012-12-31 | 7% | 2011-11-30 | 14% | yes | -14% |
| FTAI | 2022-06-13 | 2026-02-26 | +2252% | 2023-07-31 | 40% | 2023-01-31 | 61% | yes | -19% |
| CRS | 2022-07-01 | 2026-07-06 | +2249% | 2023-10-31 | 40% | 2023-01-31 | 54% | yes | -37% |
| ATI | 2020-03-12 | 2026-08-17 | +2218% | – |  | 2020-12-31 | 58% | yes | -29% |
| HWM | 2020-03-16 | 2026-08-18 | +2121% | 2024-02-29 | 16% | 2021-02-26 | 45% | yes | -16% |
| PLTR | 2022-08-11 | 2025-11-03 | +2099% | 2023-05-31 | 62% | 2023-05-31 | 62% | yes | -29% |

## 7. Daily cadence — buy the day the confirmation prints (vs acting at month-ends)

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.


**Universe: core list + fintech add-on** (financials-lane names in the pooled growth top 5% with quality above the bottom quarter join the list; exclusions kept).

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +24.1% | -40.0% | 2026-11-23 | 1.11 | 1385 | 37% | +7.4% | -2.4% | 7% | 0% | 52 / 93 | 19.0 | 32 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +23.5% | -38.7% | 2026-11-23 | 1.11 | 1385 | 37% | +7.4% | -2.4% | 7% | 0% | 52 / 93 | 19.0 | 32 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.2% | -35.6% | 2026-11-23 | 1.13 | 1213 | 38% | +7.9% | -2.3% | 7% | 0% | 70 / 101 | 18.1 | 32 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.4% | -34.8% | 2026-11-20 | 1.23 | 795 | 46% | +13.3% | -1.4% | 12% | 1% | 103 / 146 | 17.2 | 32 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.8% | -32.4% | 2026-11-20 | 1.24 | 795 | 46% | +13.3% | -1.4% | 12% | 1% | 103 / 146 | 17.2 | 32 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.6% | -29.4% | 2025-04-07 | 1.15 | 708 | 45% | +11.5% | -1.9% | 11% | 0% | 102 / 146 | 15.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.4% | -32.0% | 2026-11-20 | 1.22 | 650 | 49% | +16.6% | -0.2% | 14% | 1% | 132 / 180 | 17.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.0% | -29.4% | 2026-11-20 | 1.25 | 650 | 49% | +16.6% | -0.2% | 14% | 1% | 132 / 180 | 17.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +26.5% | -29.1% | 2025-04-07 | 1.23 | 650 | 49% | +16.8% | -0.6% | 14% | 1% | 132 / 180 | 17.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -28.5% | 2026-12-16 | 1.19 | 607 | 48% | +14.1% | -1.2% | 12% | 0% | 123 / 170 | 15.2 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +26.0% | -27.3% | 2025-04-07 | 1.28 | 797 | 49% | +15.6% | -0.8% | 13% | 1% | 133 / 181 | 21.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +25.9% | -27.3% | 2025-04-07 | 1.28 | 810 | 49% | +15.6% | -0.7% | 13% | 1% | 132 / 181 | 21.7 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +24.7% | -27.2% | 2023-05-04 | 1.23 | 627 | 53% | +36.1% | +1.7% | 18% | 3% | 197 / 346 | 32.0 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +25.9% | -29.6% | 2023-02-22 | 1.25 | 591 | 51% | +31.7% | +0.4% | 17% | 3% | 167 / 301 | 26.2 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +27.0% | -33.8% | 2026-11-20 | 1.24 | 644 | 52% | +20.6% | +0.7% | 15% | 2% | 148 / 213 | 20.2 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +26.5% | -32.0% | 2026-11-20 | 1.24 | 650 | 51% | +20.5% | +0.7% | 15% | 2% | 146 / 207 | 19.9 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +26.6% | -32.0% | 2026-11-20 | 1.24 | 661 | 51% | +20.8% | +0.2% | 15% | 2% | 140 / 206 | 20.1 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.9% | -28.1% | 2018-12-24 | 1.25 | 650 | 49% | +16.6% | -0.2% | 14% | 1% | 132 / 180 | 17.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.6% | -32.5% | 2019-03-04 | 1.14 | 650 | 49% | +16.6% | -0.2% | 14% | 1% | 132 / 180 | 17.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.7% | -31.1% | 2022-06-13 | 1.18 | 650 | 49% | +16.6% | -0.2% | 14% | 1% | 132 / 180 | 17.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +26.1% | -48.0% | 2009-03-20 | 1.08 | 650 | 49% | +16.6% | -0.2% | 14% | 1% | 132 / 180 | 17.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +22.7% | -29.1% | 2026-11-20 | 1.16 | 675 | 51% | +11.1% | +0.3% | 10% | 1% | 98 / 149 | 14.8 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +25.4% | -27.9% | 2026-11-20 | 1.23 | 663 | 49% | +14.1% | -0.3% | 13% | 2% | 119 / 171 | 16.7 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +25.2% | -30.5% | 2026-11-20 | 1.16 | 551 | 46% | +14.5% | -1.7% | 12% | 1% | 114 / 168 | 13.7 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +25.6% | -28.1% | 2026-11-20 | 1.23 | 625 | 49% | +15.6% | -0.2% | 13% | 1% | 129 / 180 | 16.6 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +27.7% | -27.1% | 2025-04-07 | 1.30 | 590 | 49% | +17.4% | -0.2% | 14% | 1% | 132 / 182 | 15.8 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +27.3% | -28.8% | 2023-02-22 | 1.29 | 538 | 49% | +17.5% | -0.2% | 14% | 1% | 131 / 182 | 14.4 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +25.6% | -28.6% | 2026-11-25 | 1.23 | 514 | 50% | +16.7% | -0.1% | 13% | 1% | 130 / 181 | 13.7 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.4% | -28.9% | 2026-11-20 | 1.39 | 893 | 50% | +18.2% | +0.0% | 13% | 1% | 121 / 165 | 21.7 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.2% | -29.1% | 2025-04-07 | 1.38 | 893 | 49% | +18.0% | -0.3% | 14% | 1% | 121 / 165 | 21.7 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +20.4% | -27.1% | 2011-10-03 | 1.11 | 650 | 49% | +16.6% | -0.2% | 14% | 1% | 132 / 180 | 17.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +22.6% | -27.7% | 2011-10-03 | 1.17 | 650 | 49% | +16.6% | -0.2% | 14% | 1% | 132 / 180 | 17.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +20.5% | -28.7% | 2022-08-26 | 1.09 | 650 | 49% | +16.6% | -0.2% | 14% | 1% | 132 / 180 | 17.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +23.3% | -25.5% | 2026-11-05 | 1.22 | 650 | 49% | +16.6% | -0.2% | 14% | 1% | 132 / 180 | 17.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +34.8% | -30.7% | 2023-02-22 | 1.36 | 650 | 49% | +16.6% | -0.2% | 14% | 1% | 132 / 180 | 17.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +29.8% | -29.5% | 2023-02-21 | 1.29 | 650 | 49% | +16.6% | -0.2% | 14% | 1% | 132 / 180 | 17.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +29.0% | -29.4% | 2026-11-20 | 1.28 | 650 | 49% | +16.6% | -0.2% | 14% | 1% | 132 / 180 | 17.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +26.4% | -29.4% | 2026-11-20 | 1.24 | 730 | 49% | +16.1% | -0.4% | 13% | 1% | 123 / 170 | 18.0 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +27.7% | -29.4% | 2026-11-20 | 1.28 | 730 | 49% | +16.1% | -0.4% | 13% | 1% | 123 / 170 | 18.0 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +30.0% | -29.4% | 2026-11-20 | 1.32 | 730 | 49% | +16.1% | -0.4% | 13% | 1% | 123 / 170 | 18.0 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +28.9% | -29.4% | 2026-11-20 | 1.31 | 730 | 49% | +16.1% | -0.4% | 13% | 1% | 123 / 170 | 18.0 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +31.2% | -29.4% | 2026-11-20 | 1.34 | 730 | 49% | +16.1% | -0.4% | 13% | 1% | 123 / 170 | 18.0 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +30.8% | -29.9% | 2020-04-03 | 1.33 | 730 | 49% | +16.1% | -0.4% | 13% | 1% | 123 / 170 | 18.0 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +28.0% | -29.4% | 2026-11-20 | 1.28 | 739 | 50% | +16.3% | -0.1% | 13% | 1% | 113 / 164 | 17.7 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +30.2% | -29.4% | 2026-11-20 | 1.33 | 739 | 50% | +16.3% | -0.1% | 13% | 1% | 113 / 164 | 17.7 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +31.0% | -29.4% | 2026-11-20 | 1.34 | 739 | 50% | +16.3% | -0.1% | 13% | 1% | 113 / 164 | 17.7 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +31.0% | -30.2% | 2020-04-03 | 1.34 | 739 | 50% | +16.3% | -0.1% | 13% | 1% | 113 / 164 | 17.7 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +28.3% | -29.4% | 2026-11-20 | 1.26 | 676 | 47% | +16.4% | -1.3% | 14% | 1% | 129 / 180 | 17.6 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +33.2% | -29.4% | 2026-11-20 | 1.36 | 676 | 47% | +16.4% | -1.3% | 14% | 1% | 129 / 180 | 17.6 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +31.8% | -29.4% | 2026-11-20 | 1.35 | 650 | 49% | +16.6% | -0.2% | 14% | 1% | 132 / 180 | 17.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +29.9% | -30.7% | 2023-02-22 | 1.26 | 650 | 49% | +16.6% | -0.2% | 14% | 1% | 132 / 180 | 17.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +33.0% | -30.7% | 2023-02-22 | 1.30 | 650 | 49% | +16.6% | -0.2% | 14% | 1% | 132 / 180 | 17.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +26.2% | -30.7% | 2023-02-22 | 1.21 | 650 | 49% | +16.6% | -0.2% | 14% | 1% | 132 / 180 | 17.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +29.0% | -30.7% | 2023-02-22 | 1.21 | 650 | 49% | +16.6% | -0.2% | 14% | 1% | 132 / 180 | 17.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +31.2% | -30.7% | 2023-02-22 | 1.27 | 650 | 49% | +16.6% | -0.2% | 14% | 1% | 132 / 180 | 17.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +30.3% | -29.4% | 2026-11-20 | 1.28 | 650 | 49% | +16.6% | -0.2% | 14% | 1% | 132 / 180 | 17.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +35.2% | -29.4% | 2026-11-20 | 1.38 | 650 | 49% | +16.6% | -0.2% | 14% | 1% | 132 / 180 | 17.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +38.4% | -29.4% | 2026-11-20 | 1.41 | 650 | 49% | +16.6% | -0.2% | 14% | 1% | 132 / 180 | 17.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +31.4% | -29.4% | 2026-11-20 | 1.33 | 650 | 49% | +16.6% | -0.2% | 14% | 1% | 132 / 180 | 17.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +34.3% | -29.4% | 2026-11-20 | 1.33 | 650 | 49% | +16.6% | -0.2% | 14% | 1% | 132 / 180 | 17.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +36.6% | -29.4% | 2026-11-20 | 1.38 | 650 | 49% | +16.6% | -0.2% | 14% | 1% | 132 / 180 | 17.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +30.5% | -29.4% | 2026-11-20 | 1.28 | 650 | 49% | +16.6% | -0.2% | 14% | 1% | 132 / 180 | 17.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +33.9% | -29.4% | 2026-11-20 | 1.34 | 650 | 49% | +16.6% | -0.2% | 14% | 1% | 132 / 180 | 17.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +35.5% | -29.4% | 2026-11-20 | 1.37 | 650 | 49% | +16.6% | -0.2% | 14% | 1% | 132 / 180 | 17.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +36.3% | -29.4% | 2026-11-20 | 1.39 | 650 | 49% | +16.6% | -0.2% | 14% | 1% | 132 / 180 | 17.3 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm, 2x in V windows | +35.4% | -28.9% | 2026-11-20 | 1.49 | 893 | 50% | +18.2% | +0.0% | 13% | 1% | 121 / 165 | 21.7 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +40.1% | -30.8% | 2010-07-02 | 1.50 | 893 | 50% | +18.2% | +0.0% | 13% | 1% | 121 / 165 | 21.7 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed [executed one close later] | +38.9% | -31.7% | 2010-07-02 | 1.46 | 893 | 49% | +18.0% | -0.3% | 14% | 1% | 121 / 165 | 21.7 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm, 2x in V windows | +35.1% | -29.9% | 2026-11-20 | 1.46 | 866 | 51% | +20.5% | +0.4% | 15% | 1% | 132 / 177 | 22.6 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +39.7% | -32.5% | 2010-07-02 | 1.47 | 866 | 51% | +20.5% | +0.4% | 15% | 1% | 132 / 177 | 22.6 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm, 2x in V windows | +34.9% | -34.4% | 2026-11-20 | 1.45 | 841 | 51% | +20.3% | +0.3% | 15% | 1% | 138 / 185 | 22.9 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +39.4% | -34.4% | 2026-11-20 | 1.45 | 841 | 51% | +20.3% | +0.3% | 15% | 1% | 138 / 185 | 22.9 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm, 2x in V windows | +33.9% | -34.6% | 2026-11-20 | 1.41 | 879 | 49% | +19.8% | -0.2% | 15% | 1% | 134 / 181 | 23.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +38.5% | -34.6% | 2026-11-20 | 1.43 | 879 | 49% | +19.8% | -0.2% | 15% | 1% | 134 / 181 | 23.5 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +35.1% | -28.9% | 2026-11-20 | 1.42 | 893 | 50% | +18.2% | +0.0% | 13% | 1% | 121 / 165 | 21.7 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book [executed one close later] | +34.6% | -29.1% | 2025-04-07 | 1.40 | 893 | 49% | +18.0% | -0.3% | 14% | 1% | 121 / 165 | 21.7 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +38.0% | -30.7% | 2010-07-02 | 1.47 | 893 | 50% | +18.2% | +0.0% | 13% | 1% | 121 / 165 | 21.7 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book [executed one close later] | +36.9% | -31.3% | 2010-07-02 | 1.43 | 893 | 49% | +18.0% | -0.3% | 14% | 1% | 121 / 165 | 21.7 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +39.4% | -30.8% | 2010-07-02 | 1.49 | 893 | 50% | +18.2% | +0.0% | 13% | 1% | 121 / 165 | 21.7 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book [executed one close later] | +38.2% | -31.7% | 2010-07-02 | 1.45 | 893 | 49% | +18.0% | -0.3% | 14% | 1% | 121 / 165 | 21.7 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.9% | -30.8% | 2010-07-02 | 1.50 | 893 | 50% | +18.2% | +0.0% | 13% | 1% | 121 / 165 | 21.7 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +38.9% | -31.7% | 2010-07-02 | 1.47 | 893 | 49% | +18.0% | -0.3% | 14% | 1% | 121 / 165 | 21.7 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.0% | -33.7% | 2026-11-20 | 1.25 | 749 | 48% | +16.4% | -0.8% | 13% | 2% | 134 / 181 | 20.0 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.1% | -30.2% | 2026-11-20 | 1.26 | 749 | 48% | +16.4% | -0.8% | 13% | 2% | 134 / 181 | 20.0 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.5% | -31.0% | 2026-12-16 | 1.25 | 759 | 47% | +14.1% | -1.2% | 11% | 1% | 122 / 167 | 18.7 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +26.2% | -43.3% | 2009-03-20 | 1.09 | 749 | 48% | +16.4% | -0.8% | 13% | 2% | 134 / 181 | 20.0 | 32 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +36.2% | -30.2% | 2026-11-20 | 1.38 | 749 | 48% | +16.4% | -0.8% | 13% | 2% | 134 / 181 | 20.0 | 32 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +23.9% | -38.7% | 2026-11-23 | 1.05 | 624 | 47% | +13.0% | -0.9% | 11% | 1% | 119 / 163 | 14.9 | 32 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +23.4% | -36.7% | 2026-11-23 | 1.05 | 624 | 47% | +13.0% | -0.9% | 11% | 1% | 119 / 163 | 14.9 | 32 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.5% | -34.5% | 2026-11-06 | 1.08 | 582 | 48% | +12.9% | -0.6% | 11% | 1% | 118 / 161 | 13.9 | 32 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +29.3% | -31.7% | 2025-04-07 | 1.27 | 667 | 49% | +19.3% | -0.0% | 14% | 1% | 152 / 200 | 19.7 | 32 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +28.3% | -29.8% | 2025-04-07 | 1.28 | 667 | 49% | +19.3% | -0.0% | 14% | 1% | 152 / 200 | 19.7 | 32 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.1% | -30.2% | 2025-04-07 | 1.25 | 681 | 49% | +17.6% | -0.3% | 13% | 1% | 123 / 184 | 18.6 | 32 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.9% | -28.4% | 2018-12-24 | 1.26 | 667 | 49% | +19.3% | -0.0% | 14% | 1% | 152 / 200 | 19.7 | 32 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.3% | -31.5% | 2019-02-13 | 1.15 | 667 | 49% | +19.3% | -0.0% | 14% | 1% | 152 / 200 | 19.7 | 32 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +24.4% | -29.5% | 2018-12-24 | 1.18 | 667 | 49% | +19.3% | -0.0% | 14% | 1% | 152 / 200 | 19.7 | 32 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +26.6% | -51.4% | 2008-10-27 | 1.08 | 667 | 49% | +19.3% | -0.0% | 14% | 1% | 152 / 200 | 19.7 | 32 |
| Db10.U75.Dn30 | daily | Caution/Exit | drift | storm | +24.6% | -39.1% | 2026-11-23 | 1.07 | 1040 | 36% | +6.6% | -2.8% | 6% | 0% | 53 / 92 | 14.1 | 24 |
| Db10.U75.Dn30 | daily | Caution/Exit | monthly EW | storm | +24.3% | -37.7% | 2026-11-23 | 1.08 | 1040 | 36% | +6.6% | -2.8% | 6% | 0% | 53 / 92 | 14.1 | 24 |
| Db10.U75.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.2% | -35.7% | 2026-11-25 | 1.07 | 914 | 38% | +6.7% | -2.6% | 6% | 0% | 70 / 99 | 13.4 | 24 |
| Db10.U75.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.1% | -37.5% | 2020-03-12 | 1.11 | 592 | 42% | +11.1% | -2.8% | 11% | 0% | 100 / 143 | 12.5 | 24 |
| Db10.U75.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.0% | -37.5% | 2020-03-12 | 1.14 | 592 | 42% | +11.1% | -2.8% | 11% | 0% | 100 / 143 | 12.5 | 24 |
| Db10.U75.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.0% | -36.4% | 2020-04-09 | 1.05 | 524 | 41% | +9.5% | -3.9% | 10% | 0% | 99 / 141 | 10.9 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +25.6% | -36.4% | 2020-03-12 | 1.10 | 489 | 47% | +13.4% | -1.5% | 12% | 1% | 119 / 171 | 12.5 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +25.8% | -36.5% | 2020-03-12 | 1.13 | 489 | 47% | +13.4% | -1.5% | 12% | 1% | 119 / 171 | 12.5 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +26.0% | -33.0% | 2020-03-12 | 1.14 | 489 | 46% | +13.5% | -1.9% | 12% | 1% | 119 / 171 | 12.5 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.9% | -31.9% | 2025-04-07 | 1.07 | 453 | 44% | +11.2% | -2.9% | 11% | 0% | 112 / 160 | 10.8 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.7% | -33.2% | 2020-03-12 | 1.10 | 489 | 47% | +13.4% | -1.5% | 12% | 1% | 119 / 171 | 12.5 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.3% | -39.4% | 2020-03-05 | 1.00 | 489 | 47% | +13.4% | -1.5% | 12% | 1% | 119 / 171 | 12.5 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.6% | -37.2% | 2020-03-20 | 1.02 | 489 | 47% | +13.4% | -1.5% | 12% | 1% | 119 / 171 | 12.5 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +23.0% | -53.9% | 2009-05-15 | 0.93 | 489 | 47% | +13.4% | -1.5% | 12% | 1% | 119 / 171 | 12.5 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +29.8% | -30.6% | 2025-04-07 | 1.29 | 715 | 48% | +16.5% | -1.3% | 13% | 1% | 108 / 157 | 16.7 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.4% | -30.9% | 2025-04-07 | 1.31 | 715 | 47% | +16.1% | -1.5% | 12% | 1% | 108 / 157 | 16.7 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +38.1% | -30.8% | 2023-10-27 | 1.37 | 715 | 48% | +16.5% | -1.3% | 13% | 1% | 108 / 157 | 16.7 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +37.4% | -32.6% | 2023-10-27 | 1.35 | 715 | 47% | +16.1% | -1.5% | 12% | 1% | 108 / 157 | 16.7 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.1% | -32.1% | 2025-04-07 | 1.16 | 589 | 47% | +13.5% | -1.5% | 12% | 1% | 129 / 176 | 15.4 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.4% | -30.3% | 2025-04-07 | 1.18 | 589 | 47% | +13.5% | -1.5% | 12% | 1% | 129 / 176 | 15.4 | 24 |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.4% | -31.8% | 2025-04-08 | 1.15 | 599 | 46% | +11.1% | -2.1% | 11% | 0% | 117 / 160 | 14.2 | 24 |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.3% | -36.0% | 2020-04-09 | 1.00 | 464 | 47% | +11.6% | -1.5% | 10% | 1% | 119 / 159 | 10.9 | 24 |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +23.9% | -35.4% | 2020-04-09 | 1.01 | 464 | 47% | +11.6% | -1.5% | 10% | 1% | 119 / 159 | 10.9 | 24 |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +22.3% | -37.0% | 2016-05-13 | 0.94 | 432 | 48% | +10.6% | -1.1% | 10% | 1% | 118 / 156 | 10.1 | 24 |
| Db10.U75.Dn30 | month-end | Caution/Exit | drift | storm | +28.9% | -32.1% | 2025-04-07 | 1.20 | 514 | 49% | +17.5% | -0.3% | 15% | 2% | 153 / 200 | 15.2 | 24 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | storm | +28.2% | -29.8% | 2025-04-07 | 1.21 | 514 | 49% | +17.5% | -0.3% | 15% | 2% | 153 / 200 | 15.2 | 24 |
| Db10.U75.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.4% | -31.5% | 2025-04-07 | 1.21 | 523 | 49% | +15.2% | -0.3% | 13% | 1% | 124 / 181 | 14.2 | 24 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.0% | -27.1% | 2018-12-24 | 1.19 | 514 | 49% | +17.5% | -0.3% | 15% | 2% | 153 / 200 | 15.2 | 24 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.5% | -31.9% | 2019-03-06 | 1.09 | 514 | 49% | +17.5% | -0.3% | 15% | 2% | 153 / 200 | 15.2 | 24 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +24.4% | -30.1% | 2008-10-27 | 1.12 | 514 | 49% | +17.5% | -0.3% | 15% | 2% | 153 / 200 | 15.2 | 24 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | none | +26.3% | -52.9% | 2008-10-27 | 1.02 | 514 | 49% | +17.5% | -0.3% | 15% | 2% | 153 / 200 | 15.2 | 24 |
| Ab10.U75.An30 | daily | Caution/Exit | drift | storm | +26.4% | -39.7% | 2026-11-25 | 1.13 | 1043 | 36% | +6.9% | -2.8% | 7% | 0% | 53 / 92 | 14.1 | 24 |
| Ab10.U75.An30 | daily | Caution/Exit | monthly EW | storm | +25.8% | -38.1% | 2026-11-25 | 1.13 | 1043 | 36% | +6.9% | -2.8% | 7% | 0% | 53 / 92 | 14.1 | 24 |
| Ab10.U75.An30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.4% | -35.9% | 2026-11-25 | 1.12 | 916 | 38% | +7.1% | -2.5% | 7% | 0% | 70 / 99 | 13.4 | 24 |
| Ab10.U75.An30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.7% | -34.6% | 2020-03-12 | 1.13 | 599 | 42% | +11.4% | -2.8% | 11% | 0% | 99 / 140 | 12.5 | 24 |
| Ab10.U75.An30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.7% | -34.1% | 2020-03-12 | 1.16 | 599 | 42% | +11.4% | -2.8% | 11% | 0% | 99 / 140 | 12.5 | 24 |
| Ab10.U75.An30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.8% | -35.8% | 2020-04-09 | 1.06 | 530 | 41% | +9.7% | -3.9% | 10% | 0% | 98 / 138 | 10.8 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.3% | -34.8% | 2020-03-12 | 1.14 | 490 | 48% | +15.1% | -1.0% | 12% | 1% | 122 / 171 | 12.5 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.0% | -34.2% | 2020-03-12 | 1.17 | 490 | 48% | +15.1% | -1.0% | 12% | 1% | 122 / 171 | 12.5 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +26.8% | -32.1% | 2020-03-12 | 1.16 | 490 | 48% | +15.2% | -1.4% | 12% | 1% | 122 / 171 | 12.5 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.9% | -32.5% | 2020-04-09 | 1.08 | 451 | 45% | +11.7% | -2.6% | 11% | 0% | 113 / 159 | 10.7 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.9% | -31.0% | 2020-03-12 | 1.14 | 490 | 48% | +15.1% | -1.0% | 12% | 1% | 122 / 171 | 12.5 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.5% | -37.7% | 2020-05-28 | 1.04 | 490 | 48% | +15.1% | -1.0% | 12% | 1% | 122 / 171 | 12.5 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.4% | -35.5% | 2020-03-20 | 1.04 | 490 | 48% | +15.1% | -1.0% | 12% | 1% | 122 / 171 | 12.5 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.0% | -54.0% | 2009-05-15 | 0.96 | 490 | 48% | +15.1% | -1.0% | 12% | 1% | 122 / 171 | 12.5 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.7% | -28.9% | 2025-04-07 | 1.32 | 725 | 49% | +17.5% | -0.8% | 13% | 0% | 112 / 156 | 16.8 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.9% | -30.4% | 2025-04-07 | 1.32 | 725 | 48% | +17.2% | -1.0% | 13% | 0% | 112 / 156 | 16.8 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.5% | -28.9% | 2025-04-07 | 1.41 | 725 | 49% | +17.5% | -0.8% | 13% | 0% | 112 / 156 | 16.8 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +38.6% | -30.4% | 2025-04-07 | 1.38 | 725 | 48% | +17.2% | -1.0% | 13% | 0% | 112 / 156 | 16.8 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.4% | -31.5% | 2025-04-07 | 1.20 | 582 | 48% | +14.5% | -1.2% | 12% | 1% | 131 / 176 | 15.2 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.8% | -29.3% | 2025-04-07 | 1.22 | 582 | 48% | +14.5% | -1.2% | 12% | 1% | 131 / 176 | 15.2 | 24 |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +26.2% | -31.2% | 2025-04-08 | 1.18 | 592 | 46% | +11.8% | -2.1% | 11% | 0% | 118 / 160 | 14.1 | 24 |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.9% | -34.2% | 2011-12-19 | 1.03 | 473 | 46% | +11.3% | -2.2% | 10% | 1% | 118 / 157 | 11.0 | 24 |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.7% | -33.6% | 2011-12-19 | 1.04 | 473 | 46% | +11.3% | -2.2% | 10% | 1% | 118 / 157 | 11.0 | 24 |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.4% | -35.9% | 2011-12-19 | 1.00 | 440 | 48% | +10.7% | -1.9% | 10% | 1% | 118 / 155 | 10.1 | 24 |
| Ab10.U75.An30 | month-end | Caution/Exit | drift | storm | +30.0% | -31.3% | 2025-04-07 | 1.23 | 505 | 49% | +18.6% | -0.3% | 14% | 2% | 153 / 200 | 15.2 | 24 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | storm | +29.2% | -28.8% | 2025-04-07 | 1.25 | 505 | 49% | +18.6% | -0.3% | 14% | 2% | 153 / 200 | 15.2 | 24 |
| Ab10.U75.An30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.7% | -30.8% | 2025-04-07 | 1.21 | 516 | 49% | +15.7% | -0.4% | 13% | 1% | 123 / 181 | 14.0 | 24 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | storm + trend half | +26.0% | -27.3% | 2018-12-24 | 1.24 | 505 | 49% | +18.6% | -0.3% | 14% | 2% | 153 / 200 | 15.2 | 24 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | storm + trend out | +22.5% | -32.6% | 2019-03-06 | 1.14 | 505 | 49% | +18.6% | -0.3% | 14% | 2% | 153 / 200 | 15.2 | 24 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | trend half | +25.1% | -30.0% | 2008-10-27 | 1.15 | 505 | 49% | +18.6% | -0.3% | 14% | 2% | 153 / 200 | 15.2 | 24 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | none | +26.9% | -52.8% | 2008-10-27 | 1.04 | 505 | 49% | +18.6% | -0.3% | 14% | 2% | 153 / 200 | 15.2 | 24 |
| Db10x5.Q100x50.U75x50.Dn30 | daily | Caution/Exit | drift | storm | +24.6% | -43.5% | 2026-11-20 | 1.04 | 1010 | 35% | +6.5% | -3.0% | 6% | 0% | 50 / 91 | 13.4 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +24.3% | -41.9% | 2026-11-20 | 1.05 | 1010 | 35% | +6.5% | -3.0% | 6% | 0% | 50 / 91 | 13.4 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.3% | -44.0% | 2026-11-20 | 1.02 | 887 | 37% | +6.6% | -2.7% | 6% | 0% | 65 / 97 | 12.7 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.2% | -42.2% | 2020-03-12 | 1.04 | 572 | 42% | +10.8% | -2.9% | 11% | 0% | 100 / 140 | 11.9 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.0% | -42.7% | 2020-03-12 | 1.06 | 572 | 42% | +10.8% | -2.9% | 11% | 0% | 100 / 140 | 11.9 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.3% | -42.4% | 2020-04-09 | 0.98 | 507 | 40% | +8.7% | -3.9% | 10% | 0% | 99 / 136 | 10.2 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +24.7% | -42.8% | 2020-03-12 | 1.02 | 471 | 47% | +13.1% | -1.3% | 12% | 1% | 121 / 169 | 11.8 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +24.8% | -43.4% | 2020-03-12 | 1.05 | 471 | 47% | +13.1% | -1.3% | 12% | 1% | 121 / 169 | 11.8 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +25.1% | -38.2% | 2020-03-12 | 1.06 | 471 | 47% | +13.1% | -1.8% | 11% | 1% | 121 / 169 | 11.8 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.2% | -39.1% | 2020-04-09 | 1.00 | 438 | 44% | +10.3% | -3.0% | 11% | 0% | 111 / 155 | 10.1 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +21.5% | -40.4% | 2020-03-12 | 1.02 | 471 | 47% | +13.1% | -1.3% | 12% | 1% | 121 / 169 | 11.8 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +17.8% | -47.6% | 2020-03-05 | 0.90 | 471 | 47% | +13.1% | -1.3% | 12% | 1% | 121 / 169 | 11.8 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +20.5% | -44.0% | 2020-03-20 | 0.95 | 471 | 47% | +13.1% | -1.3% | 12% | 1% | 121 / 169 | 11.8 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +22.1% | -53.0% | 2009-05-15 | 0.88 | 471 | 47% | +13.1% | -1.3% | 12% | 1% | 121 / 169 | 11.8 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +29.0% | -29.3% | 2025-04-07 | 1.23 | 690 | 48% | +16.2% | -1.3% | 13% | 1% | 110 / 155 | 15.9 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +29.5% | -29.6% | 2025-04-07 | 1.24 | 690 | 48% | +15.8% | -1.3% | 12% | 1% | 110 / 155 | 15.9 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +37.2% | -30.7% | 2023-10-27 | 1.31 | 690 | 48% | +16.2% | -1.3% | 13% | 1% | 110 / 155 | 15.9 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +36.6% | -32.1% | 2023-10-27 | 1.29 | 690 | 48% | +15.8% | -1.3% | 12% | 1% | 110 / 155 | 15.9 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +26.3% | -31.6% | 2020-03-12 | 1.10 | 566 | 47% | +13.0% | -1.7% | 12% | 1% | 127 / 172 | 14.5 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +25.6% | -32.1% | 2020-03-12 | 1.11 | 566 | 47% | +13.0% | -1.7% | 12% | 1% | 127 / 172 | 14.5 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +24.1% | -32.4% | 2025-04-08 | 1.07 | 580 | 45% | +10.2% | -2.8% | 10% | 0% | 114 / 155 | 13.4 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +23.2% | -39.7% | 2026-12-14 | 0.94 | 450 | 47% | +11.1% | -1.9% | 10% | 1% | 118 / 156 | 10.4 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +22.7% | -37.5% | 2020-04-09 | 0.94 | 450 | 47% | +11.1% | -1.9% | 10% | 1% | 118 / 156 | 10.4 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +21.4% | -36.6% | 2016-05-13 | 0.88 | 420 | 47% | +9.8% | -1.4% | 10% | 1% | 118 / 152 | 9.5 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | drift | storm | +27.3% | -31.4% | 2025-04-07 | 1.11 | 498 | 48% | +16.1% | -0.7% | 14% | 2% | 152 / 196 | 14.4 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +26.4% | -28.9% | 2025-04-07 | 1.11 | 498 | 48% | +16.1% | -0.7% | 14% | 2% | 152 / 196 | 14.4 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +26.7% | -30.3% | 2025-04-07 | 1.11 | 506 | 48% | +13.8% | -0.7% | 13% | 1% | 123 / 176 | 13.4 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.3% | -27.5% | 2018-12-24 | 1.09 | 498 | 48% | +16.1% | -0.7% | 14% | 2% | 152 / 196 | 14.4 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.8% | -32.7% | 2019-03-06 | 0.98 | 498 | 48% | +16.1% | -0.7% | 14% | 2% | 152 / 196 | 14.4 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +22.8% | -30.0% | 2009-07-10 | 1.03 | 498 | 48% | +16.1% | -0.7% | 14% | 2% | 152 / 196 | 14.4 | 23 |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +24.8% | -52.5% | 2008-10-27 | 0.95 | 498 | 48% | +16.1% | -0.7% | 14% | 2% | 152 / 196 | 14.4 | 23 |
| Db10x3.Q100x33.U75x50.Dn30 | daily | Caution/Exit | drift | storm | +25.0% | -41.7% | 2026-11-25 | 1.05 | 1006 | 35% | +6.5% | -3.0% | 6% | 0% | 50 / 91 | 13.4 | 23 |
| Db10x3.Q100x33.U75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +24.7% | -40.1% | 2026-11-25 | 1.06 | 1006 | 35% | +6.5% | -3.0% | 6% | 0% | 50 / 91 | 13.4 | 23 |
| Db10x3.Q100x33.U75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.1% | -37.4% | 2026-11-25 | 1.03 | 884 | 37% | +6.7% | -2.8% | 6% | 0% | 66 / 97 | 12.7 | 23 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.3% | -42.2% | 2020-03-12 | 1.04 | 569 | 42% | +10.8% | -2.9% | 11% | 0% | 101 / 140 | 11.9 | 23 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.1% | -42.7% | 2020-03-12 | 1.06 | 569 | 42% | +10.8% | -2.9% | 11% | 0% | 101 / 140 | 11.9 | 23 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.2% | -42.4% | 2020-04-09 | 0.98 | 504 | 40% | +8.8% | -3.9% | 10% | 0% | 99 / 137 | 10.4 | 23 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +24.3% | -42.8% | 2020-03-12 | 1.01 | 470 | 47% | +13.0% | -1.3% | 12% | 1% | 121 / 169 | 11.9 | 23 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +24.4% | -43.4% | 2020-03-12 | 1.04 | 470 | 47% | +13.0% | -1.3% | 12% | 1% | 121 / 169 | 11.9 | 23 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +24.6% | -38.2% | 2020-03-12 | 1.05 | 470 | 47% | +13.1% | -1.8% | 11% | 1% | 121 / 169 | 11.9 | 23 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.0% | -39.1% | 2020-04-09 | 0.99 | 436 | 44% | +10.3% | -3.0% | 11% | 0% | 111 / 155 | 10.2 | 23 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +21.2% | -40.4% | 2020-03-12 | 1.01 | 470 | 47% | +13.0% | -1.3% | 12% | 1% | 121 / 169 | 11.9 | 23 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +17.6% | -47.6% | 2020-03-05 | 0.89 | 470 | 47% | +13.0% | -1.3% | 12% | 1% | 121 / 169 | 11.9 | 23 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +20.3% | -44.0% | 2020-03-20 | 0.94 | 470 | 47% | +13.0% | -1.3% | 12% | 1% | 121 / 169 | 11.9 | 23 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +21.9% | -50.5% | 2020-03-20 | 0.88 | 470 | 47% | +13.0% | -1.3% | 12% | 1% | 121 / 169 | 11.9 | 23 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +28.7% | -29.3% | 2025-04-07 | 1.22 | 688 | 48% | +16.2% | -1.3% | 13% | 1% | 110 / 155 | 16.0 | 23 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +29.2% | -29.6% | 2025-04-07 | 1.23 | 688 | 48% | +15.8% | -1.3% | 12% | 1% | 110 / 155 | 16.0 | 23 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +36.8% | -30.7% | 2023-10-27 | 1.30 | 688 | 48% | +16.2% | -1.3% | 13% | 1% | 110 / 155 | 16.0 | 23 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +36.1% | -32.1% | 2023-10-27 | 1.28 | 688 | 48% | +15.8% | -1.3% | 12% | 1% | 110 / 155 | 16.0 | 23 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +26.1% | -31.6% | 2020-03-12 | 1.09 | 564 | 47% | +13.1% | -1.7% | 12% | 1% | 127 / 173 | 14.6 | 23 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +25.4% | -32.1% | 2020-03-12 | 1.10 | 564 | 47% | +13.1% | -1.7% | 12% | 1% | 127 / 173 | 14.6 | 23 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +24.0% | -32.4% | 2025-04-08 | 1.07 | 578 | 45% | +10.3% | -2.8% | 10% | 0% | 114 / 155 | 13.5 | 23 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +23.9% | -37.9% | 2011-12-19 | 0.96 | 449 | 47% | +11.1% | -2.0% | 10% | 1% | 118 / 156 | 10.3 | 23 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +23.4% | -37.5% | 2020-04-09 | 0.96 | 449 | 47% | +11.1% | -2.0% | 10% | 1% | 118 / 156 | 10.3 | 23 |
| Db10x3.Q100x33.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +21.7% | -36.6% | 2016-05-13 | 0.86 | 420 | 47% | +9.8% | -1.9% | 10% | 1% | 118 / 151 | 9.5 | 23 |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | Caution/Exit | drift | storm | +27.4% | -31.3% | 2025-04-07 | 1.11 | 496 | 48% | +16.1% | -0.7% | 15% | 2% | 152 / 196 | 14.4 | 23 |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +26.5% | -28.9% | 2025-04-07 | 1.11 | 496 | 48% | +16.1% | -0.7% | 15% | 2% | 152 / 196 | 14.4 | 23 |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +26.7% | -30.3% | 2025-04-07 | 1.12 | 505 | 48% | +13.8% | -0.7% | 13% | 1% | 123 / 177 | 13.4 | 23 |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.3% | -27.5% | 2018-12-24 | 1.09 | 496 | 48% | +16.1% | -0.7% | 15% | 2% | 152 / 196 | 14.4 | 23 |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.8% | -32.7% | 2019-03-06 | 0.98 | 496 | 48% | +16.1% | -0.7% | 15% | 2% | 152 / 196 | 14.4 | 23 |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +22.9% | -29.9% | 2009-07-10 | 1.03 | 496 | 48% | +16.1% | -0.7% | 15% | 2% | 152 / 196 | 14.4 | 23 |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +24.9% | -52.4% | 2008-10-27 | 0.95 | 496 | 48% | +16.1% | -0.7% | 15% | 2% | 152 / 196 | 14.4 | 23 |
| Db10x2.Q100x25.U75x33.Dn30 | daily | Caution/Exit | drift | storm | +25.2% | -40.3% | 2026-11-25 | 1.06 | 1005 | 35% | +6.6% | -3.0% | 6% | 0% | 50 / 91 | 13.4 | 23 |
| Db10x2.Q100x25.U75x33.Dn30 | daily | Caution/Exit | monthly EW | storm | +24.9% | -38.9% | 2026-11-25 | 1.06 | 1005 | 35% | +6.6% | -3.0% | 6% | 0% | 50 / 91 | 13.4 | 23 |
| Db10x2.Q100x25.U75x33.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.2% | -36.6% | 2026-11-25 | 1.04 | 884 | 37% | +6.7% | -2.7% | 6% | 0% | 66 / 97 | 12.7 | 23 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.5% | -42.2% | 2020-03-12 | 1.05 | 568 | 42% | +10.9% | -2.9% | 11% | 0% | 101 / 141 | 11.9 | 23 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.3% | -42.7% | 2020-03-12 | 1.07 | 568 | 42% | +10.9% | -2.9% | 11% | 0% | 101 / 141 | 11.9 | 23 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.2% | -42.4% | 2020-04-09 | 0.98 | 504 | 41% | +8.9% | -3.9% | 10% | 0% | 99 / 137 | 10.4 | 23 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +24.6% | -42.8% | 2020-03-12 | 1.02 | 467 | 48% | +13.3% | -1.1% | 12% | 1% | 125 / 170 | 11.9 | 23 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +24.7% | -43.4% | 2020-03-12 | 1.05 | 467 | 48% | +13.3% | -1.1% | 12% | 1% | 125 / 170 | 11.9 | 23 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +24.8% | -38.2% | 2020-03-12 | 1.06 | 467 | 48% | +13.3% | -1.5% | 12% | 1% | 125 / 170 | 11.9 | 23 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.1% | -39.1% | 2020-04-09 | 1.00 | 434 | 44% | +10.5% | -2.9% | 11% | 0% | 112 / 156 | 10.2 | 23 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +21.4% | -40.4% | 2020-03-12 | 1.02 | 467 | 48% | +13.3% | -1.1% | 12% | 1% | 125 / 170 | 11.9 | 23 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +17.8% | -47.6% | 2020-03-05 | 0.90 | 467 | 48% | +13.3% | -1.1% | 12% | 1% | 125 / 170 | 11.9 | 23 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +20.5% | -44.0% | 2020-03-20 | 0.95 | 467 | 48% | +13.3% | -1.1% | 12% | 1% | 125 / 170 | 11.9 | 23 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +22.1% | -50.5% | 2020-03-20 | 0.89 | 467 | 48% | +13.3% | -1.1% | 12% | 1% | 125 / 170 | 11.9 | 23 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +28.9% | -29.2% | 2025-04-07 | 1.23 | 686 | 48% | +16.3% | -1.1% | 13% | 1% | 111 / 155 | 16.0 | 23 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +29.3% | -29.5% | 2025-04-07 | 1.24 | 686 | 48% | +15.9% | -1.2% | 12% | 1% | 111 / 155 | 16.0 | 23 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +37.0% | -30.7% | 2023-10-27 | 1.31 | 686 | 48% | +16.3% | -1.1% | 13% | 1% | 111 / 155 | 16.0 | 23 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +36.2% | -32.1% | 2023-10-27 | 1.29 | 686 | 48% | +15.9% | -1.2% | 12% | 1% | 111 / 155 | 16.0 | 23 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +26.4% | -31.6% | 2020-03-12 | 1.10 | 561 | 47% | +13.3% | -1.4% | 12% | 1% | 129 / 173 | 14.6 | 23 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +25.7% | -32.1% | 2020-03-12 | 1.11 | 561 | 47% | +13.3% | -1.4% | 12% | 1% | 129 / 173 | 14.6 | 23 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +24.2% | -32.4% | 2025-04-08 | 1.08 | 576 | 46% | +10.4% | -2.5% | 10% | 0% | 115 / 156 | 13.5 | 23 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.2% | -37.9% | 2011-12-19 | 0.97 | 447 | 47% | +11.2% | -1.7% | 10% | 1% | 119 / 156 | 10.3 | 23 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +23.7% | -37.5% | 2020-04-09 | 0.97 | 447 | 47% | +11.2% | -1.7% | 10% | 1% | 119 / 156 | 10.3 | 23 |
| Db10x2.Q100x25.U75x33.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +21.9% | -36.6% | 2016-05-13 | 0.87 | 418 | 47% | +9.9% | -1.5% | 10% | 1% | 118 / 152 | 9.4 | 23 |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | Caution/Exit | drift | storm | +27.6% | -31.4% | 2025-04-07 | 1.11 | 496 | 49% | +16.2% | -0.6% | 15% | 2% | 153 / 196 | 14.4 | 23 |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | Caution/Exit | monthly EW | storm | +26.6% | -28.9% | 2025-04-07 | 1.12 | 496 | 49% | +16.2% | -0.6% | 15% | 2% | 153 / 196 | 14.4 | 23 |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +26.9% | -30.3% | 2025-04-07 | 1.12 | 505 | 48% | +13.9% | -0.5% | 13% | 1% | 123 / 177 | 13.4 | 23 |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.4% | -27.5% | 2018-12-24 | 1.09 | 496 | 49% | +16.2% | -0.6% | 15% | 2% | 153 / 196 | 14.4 | 23 |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.9% | -32.7% | 2019-03-06 | 0.98 | 496 | 49% | +16.2% | -0.6% | 15% | 2% | 153 / 196 | 14.4 | 23 |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +22.8% | -29.9% | 2009-07-10 | 1.03 | 496 | 49% | +16.2% | -0.6% | 15% | 2% | 153 / 196 | 14.4 | 23 |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | Caution/Exit | monthly EW | none | +24.8% | -52.4% | 2008-10-27 | 0.95 | 496 | 49% | +16.2% | -0.6% | 15% | 2% | 153 / 196 | 14.4 | 23 |
| Db8.Q75.Dn30 | daily | Caution/Exit | drift | storm | +24.0% | -41.9% | 2026-11-23 | 1.06 | 1044 | 35% | +6.5% | -2.9% | 7% | 0% | 49 / 90 | 13.8 | 24 |
| Db8.Q75.Dn30 | daily | Caution/Exit | monthly EW | storm | +23.9% | -40.5% | 2026-11-23 | 1.08 | 1044 | 35% | +6.5% | -2.9% | 7% | 0% | 49 / 90 | 13.8 | 24 |
| Db8.Q75.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.8% | -39.1% | 2026-11-25 | 1.11 | 907 | 37% | +7.2% | -2.6% | 7% | 0% | 64 / 98 | 13.1 | 24 |
| Db8.Q75.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.8% | -32.9% | 2026-11-20 | 1.12 | 594 | 42% | +10.6% | -2.9% | 10% | 1% | 98 / 137 | 12.0 | 24 |
| Db8.Q75.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.8% | -30.5% | 2025-04-07 | 1.15 | 594 | 42% | +10.6% | -2.9% | 10% | 1% | 98 / 137 | 12.0 | 24 |
| Db8.Q75.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.0% | -29.9% | 2025-04-07 | 1.08 | 518 | 42% | +9.1% | -2.9% | 9% | 0% | 99 / 138 | 10.6 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +25.6% | -30.9% | 2025-04-07 | 1.12 | 490 | 46% | +13.4% | -1.6% | 12% | 2% | 122 / 168 | 12.2 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +25.7% | -29.2% | 2025-04-07 | 1.15 | 490 | 46% | +13.4% | -1.6% | 12% | 2% | 122 / 168 | 12.2 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +25.1% | -29.4% | 2025-04-07 | 1.13 | 490 | 46% | +13.5% | -1.9% | 12% | 2% | 122 / 168 | 12.2 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.9% | -33.1% | 2026-12-16 | 1.07 | 450 | 44% | +11.5% | -2.8% | 11% | 1% | 116 / 159 | 10.6 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.4% | -28.5% | 2018-12-24 | 1.12 | 490 | 46% | +13.4% | -1.6% | 12% | 2% | 122 / 168 | 12.2 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +18.8% | -32.8% | 2019-03-04 | 1.00 | 490 | 46% | +13.4% | -1.6% | 12% | 2% | 122 / 168 | 12.2 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.2% | -30.3% | 2022-02-22 | 1.07 | 490 | 46% | +13.4% | -1.6% | 12% | 2% | 122 / 168 | 12.2 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.6% | -48.2% | 2008-10-09 | 1.00 | 490 | 46% | +13.4% | -1.6% | 12% | 2% | 122 / 168 | 12.2 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.2% | -29.9% | 2025-04-07 | 1.33 | 721 | 49% | +16.7% | -0.8% | 13% | 1% | 113 / 157 | 16.7 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.2% | -30.0% | 2025-04-07 | 1.33 | 721 | 49% | +16.4% | -0.8% | 13% | 1% | 113 / 157 | 16.7 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +38.2% | -30.1% | 2010-07-02 | 1.41 | 721 | 49% | +16.7% | -0.8% | 13% | 1% | 113 / 157 | 16.7 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +37.6% | -30.0% | 2025-04-07 | 1.39 | 721 | 49% | +16.4% | -0.8% | 13% | 1% | 113 / 157 | 16.7 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.2% | -31.6% | 2025-04-07 | 1.17 | 584 | 45% | +13.8% | -3.0% | 12% | 3% | 122 / 172 | 14.8 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.3% | -30.0% | 2025-04-07 | 1.18 | 584 | 45% | +13.8% | -3.0% | 12% | 3% | 122 / 172 | 14.8 | 24 |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.4% | -30.5% | 2025-04-08 | 1.15 | 589 | 44% | +11.6% | -3.0% | 11% | 1% | 111 / 157 | 13.6 | 24 |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.1% | -36.8% | 2026-11-23 | 1.01 | 459 | 44% | +11.7% | -3.6% | 10% | 1% | 117 / 155 | 10.6 | 24 |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +23.7% | -34.0% | 2026-11-23 | 1.01 | 459 | 44% | +11.7% | -3.6% | 10% | 1% | 117 / 155 | 10.6 | 24 |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.7% | -32.4% | 2026-12-18 | 1.01 | 424 | 46% | +11.2% | -3.4% | 11% | 1% | 117 / 154 | 9.8 | 24 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | drift | storm | +29.0% | -32.3% | 2025-04-07 | 1.22 | 511 | 48% | +17.8% | -0.7% | 14% | 2% | 151 / 195 | 14.9 | 24 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | storm | +27.9% | -30.2% | 2016-02-09 | 1.23 | 511 | 48% | +17.8% | -0.7% | 14% | 2% | 151 / 195 | 14.9 | 24 |
| Db8.Q75.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.4% | -30.4% | 2025-04-07 | 1.19 | 524 | 48% | +16.2% | -0.9% | 13% | 2% | 123 / 176 | 13.8 | 24 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.9% | -27.8% | 2018-12-24 | 1.22 | 511 | 48% | +17.8% | -0.7% | 14% | 2% | 151 / 195 | 14.9 | 24 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.6% | -30.8% | 2019-02-13 | 1.12 | 511 | 48% | +17.8% | -0.7% | 14% | 2% | 151 / 195 | 14.9 | 24 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +24.4% | -28.9% | 2018-12-24 | 1.15 | 511 | 48% | +17.8% | -0.7% | 14% | 2% | 151 / 195 | 14.9 | 24 |
| Db8.Q75.Dn30 | month-end | Caution/Exit | monthly EW | none | +26.2% | -50.7% | 2008-10-27 | 1.05 | 511 | 48% | +17.8% | -0.7% | 14% | 2% | 151 / 195 | 14.9 | 24 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit | drift | storm | +23.5% | -41.9% | 2026-11-23 | 1.02 | 1006 | 34% | +6.2% | -3.2% | 7% | 0% | 49 / 89 | 13.1 | 23 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit | monthly EW | storm | +23.4% | -40.5% | 2026-11-23 | 1.03 | 1006 | 34% | +6.2% | -3.2% | 7% | 0% | 49 / 89 | 13.1 | 23 |
| Db8x4.Q75x50.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.8% | -39.1% | 2026-11-25 | 1.04 | 873 | 36% | +6.8% | -2.7% | 7% | 0% | 63 / 96 | 12.4 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.6% | -32.9% | 2026-11-20 | 1.09 | 577 | 42% | +10.5% | -3.1% | 11% | 1% | 98 / 136 | 11.6 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.6% | -30.8% | 2025-04-07 | 1.11 | 577 | 42% | +10.5% | -3.1% | 11% | 1% | 98 / 136 | 11.6 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.0% | -30.0% | 2025-04-07 | 1.02 | 507 | 41% | +8.7% | -3.7% | 9% | 0% | 98 / 135 | 10.1 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +25.1% | -31.8% | 2025-04-07 | 1.07 | 480 | 46% | +12.8% | -2.1% | 12% | 2% | 118 / 165 | 11.7 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +25.2% | -30.0% | 2025-04-07 | 1.10 | 480 | 46% | +12.8% | -2.1% | 12% | 2% | 118 / 165 | 11.7 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +24.6% | -30.2% | 2025-04-07 | 1.08 | 480 | 45% | +13.0% | -2.4% | 11% | 2% | 118 / 165 | 11.7 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.9% | -33.1% | 2026-11-23 | 1.01 | 443 | 43% | +10.6% | -3.3% | 10% | 1% | 111 / 154 | 10.1 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.0% | -28.5% | 2018-12-24 | 1.07 | 480 | 46% | +12.8% | -2.1% | 12% | 2% | 118 / 165 | 11.7 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +18.5% | -33.2% | 2019-03-04 | 0.96 | 480 | 46% | +12.8% | -2.1% | 12% | 2% | 118 / 165 | 11.7 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.8% | -29.9% | 2022-02-23 | 1.02 | 480 | 46% | +12.8% | -2.1% | 12% | 2% | 118 / 165 | 11.7 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.1% | -48.9% | 2008-10-09 | 0.96 | 480 | 46% | +12.8% | -2.1% | 12% | 2% | 118 / 165 | 11.7 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +29.2% | -30.8% | 2025-04-07 | 1.27 | 708 | 48% | +16.4% | -1.3% | 13% | 1% | 112 / 154 | 16.1 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +29.1% | -30.9% | 2025-04-07 | 1.26 | 708 | 48% | +16.1% | -1.0% | 13% | 1% | 112 / 154 | 16.1 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +37.1% | -31.0% | 2023-10-26 | 1.35 | 708 | 48% | +16.4% | -1.3% | 13% | 1% | 112 / 154 | 16.1 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +36.4% | -31.3% | 2023-10-26 | 1.32 | 708 | 48% | +16.1% | -1.0% | 13% | 1% | 112 / 154 | 16.1 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +26.6% | -32.5% | 2025-04-07 | 1.12 | 567 | 44% | +13.2% | -3.3% | 12% | 3% | 122 / 168 | 14.1 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +25.7% | -30.9% | 2025-04-07 | 1.13 | 567 | 44% | +13.2% | -3.3% | 12% | 3% | 122 / 168 | 14.1 | 23 |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +24.6% | -31.2% | 2025-04-08 | 1.09 | 573 | 43% | +10.9% | -3.3% | 10% | 1% | 110 / 153 | 12.9 | 23 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.6% | -36.8% | 2026-11-23 | 1.00 | 443 | 44% | +11.9% | -3.6% | 10% | 1% | 115 / 154 | 10.1 | 23 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.2% | -34.0% | 2026-11-23 | 1.01 | 443 | 44% | +11.9% | -3.6% | 10% | 1% | 115 / 154 | 10.1 | 23 |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.1% | -32.4% | 2026-12-18 | 0.99 | 410 | 46% | +11.3% | -3.4% | 11% | 1% | 113 / 151 | 9.3 | 23 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | drift | storm | +28.1% | -32.7% | 2025-04-07 | 1.16 | 491 | 47% | +16.9% | -1.5% | 13% | 2% | 151 / 190 | 14.0 | 23 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm | +26.8% | -30.6% | 2025-04-07 | 1.15 | 491 | 47% | +16.9% | -1.5% | 13% | 2% | 151 / 190 | 14.0 | 23 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +26.2% | -30.8% | 2025-04-07 | 1.11 | 506 | 46% | +15.2% | -1.4% | 13% | 2% | 123 / 171 | 13.0 | 23 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.8% | -27.8% | 2018-12-24 | 1.14 | 491 | 47% | +16.9% | -1.5% | 13% | 2% | 151 / 190 | 14.0 | 23 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.5% | -30.9% | 2019-02-13 | 1.04 | 491 | 47% | +16.9% | -1.5% | 13% | 2% | 151 / 190 | 14.0 | 23 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +23.2% | -29.7% | 2008-10-27 | 1.07 | 491 | 47% | +16.9% | -1.5% | 13% | 2% | 151 / 190 | 14.0 | 23 |
| Db8x4.Q75x50.Dn30 | month-end | Caution/Exit | monthly EW | none | +25.0% | -52.0% | 2008-10-27 | 0.99 | 491 | 47% | +16.9% | -1.5% | 13% | 2% | 151 / 190 | 14.0 | 23 |
| S&P 500 | | | | | +8.7% | -53.9% | 2009-03-09 | 0.52 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db10.U75.Dn30 | Ab10.U75.An30 | Db10x5.Q100x50.U75x50.Dn30 | Db10x3.Q100x33.U75x50.Dn30 | Db10x2.Q100x25.U75x33.Dn30 | Db8.Q75.Dn30 | Db8x4.Q75x50.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -38.5% |
| 2009 | +35.1% | +26.2% | +24.2% | +26.2% | +21.8% | +21.8% | +25.3% | +22.8% | +23.5% |
| 2010 | +43.2% | +50.2% | +50.6% | +49.1% | +49.1% | +50.6% | +40.0% | +44.0% | +12.8% |
| 2011 | +4.5% | +12.2% | +2.4% | +0.1% | +0.1% | +0.1% | +15.4% | +6.8% | -0.0% |
| 2012 | +25.4% | +13.8% | +15.9% | +8.7% | +8.7% | +8.7% | +15.5% | +8.7% | +13.4% |
| 2013 | +56.4% | +43.5% | +52.3% | +43.5% | +43.5% | +43.5% | +41.0% | +43.2% | +29.6% |
| 2014 | +17.6% | +17.9% | +20.3% | +13.9% | +13.9% | +13.9% | +11.0% | +12.3% | +11.4% |
| 2015 | +21.4% | +18.6% | +21.7% | +20.3% | +20.3% | +20.3% | +21.4% | +21.4% | -0.7% |
| 2016 | +10.6% | +1.6% | +7.8% | +1.6% | +1.6% | +1.6% | +8.0% | +8.0% | +9.5% |
| 2017 | +77.2% | +58.5% | +64.3% | +59.8% | +59.8% | +59.8% | +82.4% | +82.4% | +19.4% |
| 2018 | +14.6% | +24.6% | +27.4% | +27.3% | +27.3% | +27.3% | +20.4% | +20.0% | -6.2% |
| 2019 | +49.0% | +13.7% | +14.2% | +1.5% | +1.5% | +1.5% | +32.8% | +30.3% | +28.9% |
| 2020 | +85.8% | +64.9% | +72.5% | +72.3% | +72.3% | +72.3% | +102.2% | +107.8% | +16.3% |
| 2021 | +28.3% | +59.4% | +48.6% | +60.3% | +60.3% | +60.3% | +28.4% | +28.8% | +26.9% |
| 2022 | -16.0% | -15.2% | -15.0% | -15.2% | -15.2% | -15.2% | -16.3% | -16.4% | -19.4% |
| 2023 | +33.7% | +43.8% | +48.1% | +42.6% | +42.6% | +42.6% | +42.7% | +41.5% | +24.2% |
| 2024 | +37.1% | +50.1% | +49.0% | +51.9% | +52.4% | +53.7% | +41.1% | +42.0% | +23.3% |
| 2025 | +28.3% | +23.9% | +25.3% | +33.5% | +33.5% | +33.1% | +15.9% | +17.5% | +16.4% |
| 2026 | +10.1% | +23.4% | +27.9% | +23.0% | +19.9% | +23.0% | +13.7% | +14.2% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db10.U75.Dn30 | Ab10.U75.An30 | Db10x5.Q100x50.U75x50.Dn30 | Db10x3.Q100x33.U75x50.Dn30 | Db10x2.Q100x25.U75x33.Dn30 | Db8.Q75.Dn30 | Db8x4.Q75x50.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -4.4% | -5.3% | -5.5% | -5.6% | -5.6% | -5.6% | -4.4% | -4.2% | -38.5% |
| 2009 | +38.7% | +27.7% | +28.6% | +28.0% | +28.0% | +28.0% | +30.8% | +31.6% | +23.5% |
| 2010 | +40.9% | +50.7% | +52.0% | +47.7% | +47.7% | +49.4% | +45.2% | +47.0% | +12.8% |
| 2011 | +6.7% | +10.4% | +3.3% | -0.7% | -0.7% | -0.7% | +20.0% | +12.1% | -0.0% |
| 2012 | +30.0% | +20.0% | +22.7% | +14.9% | +14.9% | +14.9% | +21.3% | +14.6% | +13.4% |
| 2013 | +57.2% | +56.0% | +64.0% | +55.6% | +55.6% | +55.6% | +49.2% | +47.4% | +29.6% |
| 2014 | +21.1% | +18.2% | +22.3% | +15.1% | +15.1% | +15.1% | +12.7% | +10.0% | +11.4% |
| 2015 | +21.4% | +20.2% | +19.3% | +19.1% | +19.1% | +19.1% | +21.8% | +19.4% | -0.7% |
| 2016 | +7.6% | +6.1% | +12.8% | +6.3% | +6.3% | +6.3% | +10.9% | +8.1% | +9.5% |
| 2017 | +64.7% | +56.1% | +56.3% | +56.1% | +56.1% | +56.1% | +75.7% | +76.6% | +19.4% |
| 2018 | +14.0% | +22.3% | +27.2% | +23.3% | +23.3% | +23.3% | +15.9% | +18.5% | -6.2% |
| 2019 | +53.2% | +35.5% | +34.3% | +34.4% | +34.4% | +34.4% | +42.4% | +36.4% | +28.9% |
| 2020 | +84.3% | +79.7% | +81.5% | +82.2% | +82.2% | +82.2% | +89.4% | +93.5% | +16.3% |
| 2021 | +31.8% | +39.5% | +38.7% | +36.6% | +36.6% | +36.6% | +32.5% | +28.6% | +26.9% |
| 2022 | -15.3% | -15.3% | -15.5% | -14.8% | -14.8% | -14.8% | -16.4% | -16.1% | -19.4% |
| 2023 | +39.0% | +51.4% | +58.1% | +45.3% | +45.3% | +45.3% | +41.9% | +45.4% | +24.2% |
| 2024 | +49.7% | +53.6% | +50.1% | +52.6% | +52.6% | +52.4% | +55.9% | +57.4% | +23.3% |
| 2025 | +27.9% | +29.5% | +27.2% | +31.4% | +31.4% | +31.4% | +24.8% | +24.3% | +16.4% |
| 2026 | +11.9% | +19.0% | +19.8% | +16.3% | +17.7% | +19.1% | +6.9% | +7.8% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Db10.U75.Dn30 | Ab10.U75.An30 | Db10x5.Q100x50.U75x50.Dn30 | Db10x3.Q100x33.U75x50.Dn30 | Db10x2.Q100x25.U75x33.Dn30 | Db8.Q75.Dn30 | Db8x4.Q75x50.Dn30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -38.5% |
| 2009 | +34.5% | +26.5% | +24.5% | +26.5% | +21.8% | +21.8% | +25.5% | +22.9% | +23.5% |
| 2010 | +43.9% | +49.7% | +50.0% | +48.8% | +48.7% | +50.2% | +39.4% | +43.3% | +12.8% |
| 2011 | +4.6% | +11.6% | +1.6% | -0.9% | -0.9% | -0.9% | +15.6% | +6.4% | -0.0% |
| 2012 | +25.6% | +13.1% | +15.3% | +8.8% | +8.8% | +8.8% | +14.3% | +8.6% | +13.4% |
| 2013 | +59.3% | +43.1% | +52.9% | +43.3% | +43.3% | +43.3% | +40.5% | +43.0% | +29.6% |
| 2014 | +23.2% | +17.3% | +27.7% | +12.9% | +12.9% | +12.9% | +9.4% | +10.7% | +11.4% |
| 2015 | +22.6% | +19.2% | +23.0% | +21.4% | +21.4% | +21.4% | +22.8% | +22.8% | -0.7% |
| 2016 | +9.0% | -0.5% | +5.7% | -0.5% | -0.5% | -0.5% | +5.5% | +5.5% | +9.5% |
| 2017 | +79.7% | +59.6% | +67.5% | +60.9% | +60.9% | +60.9% | +85.0% | +85.0% | +19.4% |
| 2018 | +14.2% | +25.9% | +27.5% | +28.5% | +28.5% | +28.5% | +20.1% | +19.8% | -6.2% |
| 2019 | +47.3% | +14.6% | +13.7% | +3.1% | +3.1% | +3.1% | +31.2% | +28.6% | +28.9% |
| 2020 | +92.4% | +71.7% | +79.0% | +78.8% | +78.8% | +78.8% | +111.0% | +117.2% | +16.3% |
| 2021 | +28.3% | +59.8% | +49.1% | +60.7% | +60.7% | +60.7% | +29.0% | +29.4% | +26.9% |
| 2022 | -16.3% | -15.5% | -15.2% | -15.5% | -15.5% | -15.5% | -16.5% | -16.6% | -19.4% |
| 2023 | +32.2% | +43.5% | +47.7% | +42.1% | +42.1% | +42.1% | +41.8% | +40.3% | +24.2% |
| 2024 | +37.6% | +48.2% | +46.7% | +49.9% | +50.1% | +51.3% | +42.7% | +42.2% | +23.3% |
| 2025 | +25.4% | +21.5% | +22.5% | +31.6% | +31.7% | +31.3% | +13.2% | +14.8% | +16.4% |
| 2026 | +9.8% | +22.0% | +27.1% | +21.0% | +18.3% | +21.0% | +14.1% | +14.6% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +3.4% | +57.1% | +111.8% | +34.8% | +69.3% |  | +55.3% |
| G15.Q75.G67 | daily | monthly EW | storm | +3.1% | +59.4% | +108.7% | +36.7% | +66.0% |  | +54.8% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +26.9% | +60.5% | +134.2% | +32.4% | +63.4% |  | +63.5% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +27.2% | +62.8% | +129.1% | +32.8% | +61.5% |  | +62.7% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +25.8% | +60.1% | +129.0% | +33.3% | +64.6% |  | +62.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +26.3% | +61.9% | +122.2% | +34.8% | +63.7% |  | +61.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +20.1% | +58.7% | +119.5% | +36.7% | +62.8% |  | +59.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +25.8% | +65.8% | +119.1% | +34.4% | +56.8% |  | +60.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +25.8% | +64.9% | +121.9% | +34.4% | +56.7% |  | +60.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +21.5% | +59.3% | +111.1% | +30.1% | +48.1% |  | +54.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +24.6% | +57.6% | +120.3% | +30.8% | +53.6% |  | +57.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +24.1% | +64.2% | +125.5% | +32.0% | +60.0% |  | +61.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +24.1% | +62.8% | +119.1% | +31.4% | +57.3% |  | +58.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +22.3% | +63.3% | +125.4% | +30.5% | +59.4% |  | +60.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +24.8% | +42.7% | +93.6% | +31.0% | +46.0% |  | +47.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +23.2% | +25.3% | +68.1% | +27.2% | +29.5% |  | +34.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +30.1% | +47.6% | +103.7% | +32.5% | +50.7% |  | +52.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +36.2% | +72.6% | +145.1% | +43.7% | +74.0% |  | +74.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +22.4% | +31.0% | +73.9% | +28.5% | +36.8% |  | +38.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +24.8% | +37.5% | +92.1% | +35.5% | +34.3% |  | +44.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +29.5% | +31.0% | +68.2% | +27.7% | +36.8% |  | +38.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +26.3% | +41.3% | +91.5% | +26.4% | +31.7% |  | +43.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +57.0% | +99.2% | +193.8% | +43.3% | +104.1% |  | +99.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +46.6% | +73.0% | +128.8% | +28.8% | +74.6% |  | +70.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +43.9% | +74.5% | +128.2% | +30.3% | +65.9% |  | +68.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +26.3% | +58.0% | +108.9% | +34.8% | +63.0% |  | +58.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +26.3% | +66.3% | +127.6% | +34.8% | +70.6% |  | +65.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +26.3% | +80.6% | +153.3% | +34.8% | +97.3% |  | +78.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +26.3% | +74.9% | +147.6% | +34.8% | +78.5% |  | +72.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +26.3% | +89.7% | +175.1% | +34.8% | +106.2% |  | +86.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +26.3% | +83.5% | +165.6% | +34.8% | +110.5% |  | +84.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +26.3% | +79.9% | +135.8% | +34.8% | +60.9% |  | +67.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +26.3% | +103.0% | +160.2% | +34.8% | +79.4% |  | +80.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +26.3% | +110.3% | +179.6% | +34.8% | +82.2% |  | +86.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +26.3% | +105.7% | +172.0% | +34.8% | +90.5% |  | +85.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +41.5% | +61.9% | +122.2% | +33.9% | +63.7% |  | +64.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +41.5% | +99.2% | +193.8% | +33.9% | +104.1% |  | +94.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +26.3% | +99.2% | +193.8% | +34.8% | +104.1% |  | +91.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +57.0% | +61.9% | +122.2% | +43.3% | +63.7% |  | +69.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +57.0% | +61.9% | +122.2% | +73.8% | +63.7% |  | +75.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +16.6% | +61.9% | +122.2% | +30.3% | +63.7% |  | +59.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +57.0% | +61.9% | +122.2% | +43.3% | +63.7% |  | +69.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +57.0% | +61.9% | +122.2% | +71.3% | +63.7% |  | +75.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +56.5% | +61.9% | +122.2% | +51.8% | +63.7% |  | +71.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +56.5% | +99.2% | +193.8% | +51.8% | +104.1% |  | +101.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +56.5% | +99.2% | +193.8% | +84.1% | +104.1% |  | +107.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +18.3% | +99.2% | +193.8% | +34.8% | +104.1% |  | +90.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +56.5% | +99.2% | +193.8% | +51.8% | +104.1% |  | +101.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +56.5% | +99.2% | +193.8% | +81.4% | +104.1% |  | +107.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +48.3% | +62.1% | +136.9% | +57.1% | +78.4% |  | +76.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +55.4% | +68.6% | +160.2% | +75.1% | +100.6% |  | +92.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +58.7% | +80.2% | +177.2% | +79.8% | +104.0% |  | +100.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +60.8% | +88.4% | +191.1% | +81.5% | +104.1% |  | +105.2% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +26.0% | +56.3% | +126.2% | +36.8% | +76.3% |  | +64.3% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +26.5% | +57.7% | +120.0% | +39.2% | +72.3% |  | +63.2% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +36.4% | +68.2% | +142.3% | +47.8% | +82.8% |  | +75.5% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +56.9% | +94.0% | +189.4% | +75.2% | +115.1% |  | +106.1% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +25.6% | +49.7% | +116.9% | +24.8% | +61.8% |  | +55.8% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +25.3% | +52.7% | +114.7% | +25.4% | +59.6% |  | +55.5% |
| G15.Q75.G67 | month-end | drift | storm | +30.3% | +63.0% | +133.5% | +38.6% | +73.5% |  | +67.8% |
| G15.Q75.G67 | month-end | monthly EW | storm | +30.2% | +64.0% | +123.3% | +40.1% | +66.5% |  | +64.8% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +27.8% | +42.9% | +93.9% | +35.5% | +48.1% |  | +49.7% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +25.6% | +24.0% | +67.8% | +31.0% | +31.2% |  | +35.9% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +32.3% | +46.9% | +105.4% | +41.2% | +52.9% |  | +55.7% |
| G15.Q75.G67 | month-end | monthly EW | none | +39.1% | +72.9% | +149.6% | +50.5% | +77.2% |  | +77.8% |
| Db10.U75.Dn30 | daily | drift | storm | +28.8% | +37.3% | +135.5% | +39.2% | +73.8% |  | +62.9% |
| Db10.U75.Dn30 | daily | monthly EW | storm | +28.1% | +36.9% | +128.6% | +38.7% | +69.3% |  | +60.3% |
| Db10.U75.Dn30 | daily, 3-day confirmation | drift | storm | +24.6% | +18.4% | +130.8% | +41.6% | +64.5% |  | +56.0% |
| Db10.U75.Dn30 | daily, 3-day confirmation | monthly EW | storm | +24.1% | +18.2% | +120.7% | +39.6% | +61.0% |  | +52.7% |
| Db10.U75.Dn30 | daily, 5-day confirmation | drift | storm | +17.2% | +23.6% | +132.1% | +45.1% | +65.4% |  | +56.7% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | storm | +17.0% | +22.4% | +123.4% | +45.3% | +63.9% |  | +54.4% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +16.6% | +22.1% | +120.6% | +47.4% | +64.1% |  | +54.1% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +15.4% | +7.0% | +95.4% | +39.4% | +46.3% |  | +40.7% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +13.7% | -6.9% | +70.1% | +33.5% | +29.9% |  | +28.1% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +13.9% | +10.3% | +111.4% | +43.1% | +51.0% |  | +45.9% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | none | +13.8% | +29.8% | +160.0% | +55.5% | +74.4% |  | +66.7% |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | drift | storm | +25.1% | +34.9% | +122.8% | +46.2% | +80.3% |  | +61.9% |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +25.1% | +33.3% | +114.3% | +46.4% | +74.2% |  | +58.6% |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +21.2% | +29.1% | +134.0% | +27.4% | +74.2% |  | +57.2% |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +20.9% | +28.7% | +126.6% | +27.4% | +65.4% |  | +53.8% |
| Db10.U75.Dn30 | month-end | drift | storm | +18.1% | +45.5% | +139.1% | +52.9% | +81.6% |  | +67.4% |
| Db10.U75.Dn30 | month-end | monthly EW | storm | +18.0% | +44.8% | +127.3% | +52.9% | +72.0% |  | +63.0% |
| Db10.U75.Dn30 | month-end | monthly EW | storm + trend half | +16.6% | +26.5% | +96.7% | +45.8% | +54.3% |  | +48.0% |
| Db10.U75.Dn30 | month-end | monthly EW | storm + trend out | +15.3% | +10.1% | +69.4% | +39.0% | +37.8% |  | +34.3% |
| Db10.U75.Dn30 | month-end | monthly EW | trend half | +18.4% | +29.9% | +110.3% | +52.6% | +59.7% |  | +54.1% |
| Db10.U75.Dn30 | month-end | monthly EW | none | +21.2% | +52.2% | +158.3% | +62.7% | +83.9% |  | +75.7% |
| Ab10.U75.An30 | daily | drift | storm | +27.1% | +43.3% | +122.1% | +45.3% | +71.1% |  | +61.8% |
| Ab10.U75.An30 | daily | monthly EW | storm | +26.3% | +43.4% | +115.5% | +44.7% | +67.2% |  | +59.4% |
| Ab10.U75.An30 | daily, 3-day confirmation | drift | storm | +24.4% | +20.8% | +125.8% | +45.3% | +63.2% |  | +55.9% |
| Ab10.U75.An30 | daily, 3-day confirmation | monthly EW | storm | +23.9% | +21.6% | +117.9% | +43.5% | +60.3% |  | +53.4% |
| Ab10.U75.An30 | daily, 5-day confirmation | drift | storm | +15.4% | +22.5% | +121.8% | +49.2% | +64.1% |  | +54.6% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm | +15.1% | +22.9% | +115.5% | +49.6% | +62.6% |  | +53.1% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +14.5% | +20.3% | +114.4% | +52.1% | +61.4% |  | +52.5% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm + trend half | +13.5% | +7.9% | +88.7% | +44.0% | +45.2% |  | +39.9% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm + trend out | +11.9% | -5.7% | +64.4% | +38.5% | +29.0% |  | +27.6% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | trend half | +12.1% | +11.2% | +104.1% | +40.5% | +49.3% |  | +43.4% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | none | +12.0% | +30.3% | +150.9% | +53.4% | +71.5% |  | +63.6% |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | drift | storm | +23.3% | +36.6% | +114.5% | +53.5% | +75.0% |  | +60.6% |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | monthly EW | storm | +23.2% | +35.9% | +107.4% | +53.7% | +72.1% |  | +58.5% |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +20.6% | +34.6% | +123.5% | +30.6% | +66.0% |  | +55.1% |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +20.2% | +34.3% | +117.2% | +30.8% | +62.6% |  | +53.0% |
| Ab10.U75.An30 | month-end | drift | storm | +18.8% | +43.5% | +127.5% | +59.5% | +74.8% |  | +64.8% |
| Ab10.U75.An30 | month-end | monthly EW | storm | +18.8% | +42.7% | +116.6% | +59.6% | +67.7% |  | +61.1% |
| Ab10.U75.An30 | month-end | monthly EW | storm + trend half | +18.8% | +24.7% | +88.2% | +52.3% | +51.0% |  | +47.0% |
| Ab10.U75.An30 | month-end | monthly EW | storm + trend out | +18.8% | +8.5% | +62.7% | +45.2% | +35.3% |  | +34.1% |
| Ab10.U75.An30 | month-end | monthly EW | trend half | +18.8% | +28.0% | +100.8% | +55.7% | +55.9% |  | +51.8% |
| Ab10.U75.An30 | month-end | monthly EW | none | +18.8% | +50.0% | +145.5% | +65.4% | +78.6% |  | +71.7% |
| Db10x5.Q100x50.U75x50.Dn30 | daily | drift | storm | +28.8% | +40.8% | +146.3% | +36.4% | +74.2% |  | +65.3% |
| Db10x5.Q100x50.U75x50.Dn30 | daily | monthly EW | storm | +28.1% | +41.1% | +139.9% | +36.4% | +70.1% |  | +63.1% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | drift | storm | +24.6% | +9.9% | +135.7% | +41.1% | +74.9% |  | +57.2% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +24.1% | +8.8% | +125.7% | +39.2% | +71.7% |  | +53.9% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | drift | storm | +17.2% | +11.2% | +139.6% | +43.7% | +75.5% |  | +57.4% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +17.0% | +9.3% | +131.1% | +44.0% | +74.2% |  | +55.1% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +16.6% | +12.7% | +127.0% | +44.4% | +73.7% |  | +54.9% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +15.4% | -4.5% | +97.8% | +37.2% | +55.1% |  | +40.2% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +13.7% | -17.0% | +68.2% | +30.4% | +37.4% |  | +26.6% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +13.9% | -1.6% | +113.9% | +43.6% | +60.1% |  | +46.0% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +13.8% | +15.8% | +169.0% | +57.0% | +85.3% |  | +68.2% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +25.1% | +32.1% | +133.0% | +43.9% | +90.4% |  | +64.9% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +25.1% | +29.9% | +123.8% | +44.5% | +84.5% |  | +61.6% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +21.2% | +31.0% | +137.9% | +28.0% | +74.8% |  | +58.6% |
| Db10x5.Q100x50.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +20.9% | +29.9% | +129.9% | +28.0% | +66.2% |  | +55.0% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | drift | storm | +18.7% | +44.9% | +147.0% | +46.4% | +85.2% |  | +68.4% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | storm | +18.8% | +43.8% | +132.7% | +46.7% | +75.2% |  | +63.4% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | storm + trend half | +17.7% | +25.7% | +99.8% | +40.0% | +56.6% |  | +48.0% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | storm + trend out | +16.7% | +9.3% | +70.8% | +33.4% | +39.3% |  | +33.9% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | trend half | +19.5% | +29.0% | +113.3% | +47.6% | +61.9% |  | +54.3% |
| Db10x5.Q100x50.U75x50.Dn30 | month-end | monthly EW | none | +22.1% | +51.2% | +163.7% | +57.4% | +87.0% |  | +76.3% |
| Db10x3.Q100x33.U75x50.Dn30 | daily | drift | storm | +31.0% | +40.8% | +146.3% | +36.4% | +75.8% |  | +66.0% |
| Db10x3.Q100x33.U75x50.Dn30 | daily | monthly EW | storm | +30.6% | +41.1% | +139.9% | +36.4% | +71.5% |  | +63.9% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 3-day confirmation | drift | storm | +27.9% | +9.9% | +135.7% | +41.1% | +75.3% |  | +58.0% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +27.9% | +8.8% | +125.7% | +39.2% | +72.1% |  | +54.7% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | drift | storm | +12.9% | +11.2% | +139.6% | +43.7% | +75.5% |  | +56.6% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +12.9% | +9.3% | +131.1% | +44.0% | +74.2% |  | +54.3% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +10.9% | +12.7% | +127.0% | +44.4% | +73.7% |  | +53.8% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +12.9% | -4.5% | +97.8% | +37.2% | +55.1% |  | +39.7% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +12.9% | -17.0% | +68.2% | +30.4% | +37.4% |  | +26.4% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +12.9% | -1.6% | +113.9% | +43.6% | +60.1% |  | +45.8% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +12.9% | +15.8% | +169.0% | +57.0% | +85.3% |  | +68.0% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +20.3% | +32.1% | +133.0% | +43.9% | +90.5% |  | +64.0% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +20.5% | +29.9% | +123.8% | +44.5% | +84.5% |  | +60.6% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +23.4% | +31.0% | +137.9% | +28.0% | +74.8% |  | +59.0% |
| Db10x3.Q100x33.U75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +23.3% | +29.9% | +129.9% | +28.0% | +66.2% |  | +55.5% |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | drift | storm | +18.7% | +44.9% | +147.0% | +46.4% | +85.1% |  | +68.4% |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | monthly EW | storm | +18.8% | +43.8% | +132.7% | +46.7% | +75.2% |  | +63.4% |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | monthly EW | storm + trend half | +17.7% | +25.7% | +99.8% | +40.0% | +56.6% |  | +48.0% |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | monthly EW | storm + trend out | +16.7% | +9.3% | +70.8% | +33.4% | +39.3% |  | +33.9% |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | monthly EW | trend half | +19.5% | +29.0% | +113.3% | +47.6% | +61.9% |  | +54.3% |
| Db10x3.Q100x33.U75x50.Dn30 | month-end | monthly EW | none | +22.1% | +51.2% | +163.7% | +57.4% | +87.0% |  | +76.3% |
| Db10x2.Q100x25.U75x33.Dn30 | daily | drift | storm | +31.0% | +40.8% | +146.3% | +36.4% | +75.8% |  | +66.0% |
| Db10x2.Q100x25.U75x33.Dn30 | daily | monthly EW | storm | +30.6% | +41.1% | +139.9% | +36.4% | +71.5% |  | +63.9% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 3-day confirmation | drift | storm | +27.9% | +9.9% | +135.7% | +41.1% | +75.3% |  | +58.0% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 3-day confirmation | monthly EW | storm | +27.9% | +8.8% | +125.7% | +39.2% | +72.1% |  | +54.7% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | drift | storm | +12.9% | +11.2% | +139.6% | +43.7% | +75.5% |  | +56.6% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | monthly EW | storm | +12.9% | +9.3% | +131.1% | +44.0% | +74.2% |  | +54.3% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +10.9% | +12.7% | +127.0% | +44.4% | +73.7% |  | +53.8% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +12.9% | -4.5% | +97.8% | +37.2% | +55.1% |  | +39.7% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +12.9% | -17.0% | +68.2% | +30.4% | +37.4% |  | +26.4% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +12.9% | -1.6% | +113.9% | +43.6% | +60.1% |  | +45.8% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation | monthly EW | none | +12.9% | +15.8% | +169.0% | +57.0% | +85.3% |  | +68.0% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation, list join | drift | storm | +20.3% | +32.1% | +133.0% | +43.9% | +90.4% |  | +63.9% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +20.5% | +29.9% | +123.8% | +44.5% | +84.5% |  | +60.6% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +23.4% | +31.0% | +137.9% | +28.0% | +74.8% |  | +59.0% |
| Db10x2.Q100x25.U75x33.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +23.3% | +29.9% | +129.9% | +28.0% | +66.2% |  | +55.5% |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | drift | storm | +18.7% | +44.9% | +147.0% | +46.4% | +85.1% |  | +68.4% |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | monthly EW | storm | +18.8% | +43.8% | +132.7% | +46.7% | +75.2% |  | +63.4% |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | monthly EW | storm + trend half | +17.7% | +25.7% | +99.8% | +40.0% | +56.6% |  | +48.0% |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | monthly EW | storm + trend out | +16.7% | +9.3% | +70.8% | +33.4% | +39.3% |  | +33.9% |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | monthly EW | trend half | +19.5% | +29.0% | +113.3% | +47.6% | +61.9% |  | +54.3% |
| Db10x2.Q100x25.U75x33.Dn30 | month-end | monthly EW | none | +22.1% | +51.2% | +163.7% | +57.4% | +87.0% |  | +76.3% |
| Db8.Q75.Dn30 | daily | drift | storm | +26.4% | +39.6% | +140.4% | +35.1% | +50.4% |  | +58.4% |
| Db8.Q75.Dn30 | daily | monthly EW | storm | +26.3% | +42.4% | +136.3% | +36.3% | +47.3% |  | +57.7% |
| Db8.Q75.Dn30 | daily, 3-day confirmation | drift | storm | +16.7% | +43.6% | +163.7% | +41.1% | +44.0% |  | +61.8% |
| Db8.Q75.Dn30 | daily, 3-day confirmation | monthly EW | storm | +16.1% | +46.2% | +157.9% | +40.6% | +42.5% |  | +60.7% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | drift | storm | +18.2% | +42.3% | +164.0% | +43.1% | +41.0% |  | +61.7% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | storm | +17.9% | +43.9% | +153.5% | +44.0% | +40.3% |  | +59.9% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +10.9% | +39.7% | +146.6% | +46.9% | +38.6% |  | +56.5% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +15.8% | +28.3% | +117.8% | +39.2% | +24.0% |  | +45.0% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +13.8% | +14.0% | +86.2% | +34.5% | +8.9% |  | +31.5% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +20.8% | +32.3% | +128.1% | +45.4% | +28.3% |  | +51.0% |
| Db8.Q75.Dn30 | daily, 5-day confirmation | monthly EW | none | +27.1% | +52.6% | +177.1% | +56.1% | +50.1% |  | +72.6% |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | drift | storm | +24.5% | +41.3% | +150.3% | +41.3% | +63.0% |  | +64.1% |
| Db8.Q75.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +24.4% | +42.6% | +140.5% | +42.6% | +56.6% |  | +61.3% |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +22.5% | +40.6% | +144.1% | +28.3% | +61.6% |  | +59.4% |
| Db8.Q75.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +22.6% | +43.4% | +139.8% | +28.9% | +52.8% |  | +57.5% |
| Db8.Q75.Dn30 | month-end | drift | storm | +22.0% | +50.8% | +149.1% | +41.7% | +66.2% |  | +65.9% |
| Db8.Q75.Dn30 | month-end | monthly EW | storm | +21.9% | +52.8% | +133.5% | +43.2% | +57.5% |  | +61.8% |
| Db8.Q75.Dn30 | month-end | monthly EW | storm + trend half | +21.9% | +35.2% | +101.3% | +37.5% | +41.6% |  | +47.5% |
| Db8.Q75.Dn30 | month-end | monthly EW | storm + trend out | +21.9% | +19.3% | +72.8% | +32.0% | +26.7% |  | +34.5% |
| Db8.Q75.Dn30 | month-end | monthly EW | trend half | +21.9% | +38.8% | +114.1% | +45.2% | +46.4% |  | +53.3% |
| Db8.Q75.Dn30 | month-end | monthly EW | none | +21.9% | +60.5% | +162.7% | +54.3% | +68.1% |  | +73.5% |
| Db8x4.Q75x50.Dn30 | daily | drift | storm | +24.1% | +36.0% | +145.3% | +37.5% | +52.1% |  | +59.0% |
| Db8x4.Q75x50.Dn30 | daily | monthly EW | storm | +24.1% | +38.8% | +140.3% | +39.1% | +49.6% |  | +58.4% |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | drift | storm | +13.6% | +40.9% | +165.6% | +42.1% | +44.2% |  | +61.3% |
| Db8x4.Q75x50.Dn30 | daily, 3-day confirmation | monthly EW | storm | +13.2% | +43.7% | +159.8% | +41.7% | +42.6% |  | +60.2% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | drift | storm | +14.9% | +39.5% | +167.5% | +41.7% | +45.2% |  | +61.7% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm | +14.8% | +41.3% | +157.0% | +42.8% | +44.8% |  | +60.1% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +7.9% | +36.6% | +149.8% | +46.0% | +44.0% |  | +56.9% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +12.8% | +25.7% | +117.0% | +38.0% | +28.8% |  | +44.5% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +10.8% | +11.5% | +82.2% | +33.2% | +14.0% |  | +30.3% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +17.6% | +29.6% | +127.3% | +44.1% | +33.4% |  | +50.4% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation | monthly EW | none | +23.8% | +49.8% | +181.0% | +54.8% | +54.8% |  | +72.8% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | drift | storm | +22.3% | +39.1% | +154.1% | +43.2% | +67.3% |  | +65.2% |
| Db8x4.Q75x50.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +22.4% | +40.4% | +144.4% | +44.9% | +61.0% |  | +62.6% |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +20.1% | +40.4% | +141.9% | +33.8% | +58.2% |  | +58.9% |
| Db8x4.Q75x50.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +20.2% | +43.4% | +137.3% | +35.0% | +50.8% |  | +57.4% |
| Db8x4.Q75x50.Dn30 | month-end | drift | storm | +22.4% | +45.2% | +156.7% | +44.9% | +67.1% |  | +67.3% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm | +22.4% | +46.3% | +138.9% | +46.7% | +58.8% |  | +62.6% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm + trend half | +22.4% | +29.1% | +104.9% | +40.5% | +42.8% |  | +47.9% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | storm + trend out | +22.4% | +13.5% | +74.9% | +34.3% | +27.7% |  | +34.6% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | trend half | +22.4% | +32.5% | +117.7% | +48.3% | +47.6% |  | +53.7% |
| Db8x4.Q75x50.Dn30 | month-end | monthly EW | none | +22.4% | +53.7% | +168.4% | +58.1% | +69.5% |  | +74.4% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -4.4% | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm [executed one close later] | -7.2% | -27.7% | -21.6% | -23.6% | -28.2% | -27.4% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -4.4% | -26.5% | -22.6% | -22.3% | -26.2% | -25.6% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -4.4% | -26.5% | -22.6% | -22.3% | -26.2% | -25.6% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -4.4% | -24.4% | -22.9% | -25.4% | -26.3% | -24.3% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -4.4% | -25.3% | -22.8% | -26.8% | -25.6% | -27.2% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -4.4% | -27.9% | -23.1% | -27.1% | -27.0% | -33.8% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -4.4% | -29.0% | -23.1% | -26.2% | -26.9% | -30.4% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -4.4% | -27.1% | -23.3% | -25.8% | -27.6% | -30.4% |
| G15.Q75.G67 | storm + trend half | -2.2% | -28.1% | -18.5% | -23.6% | -23.2% | -26.1% |
| G15.Q75.G67 | storm + trend out | 0.0% | -30.6% | -13.9% | -23.6% | -19.5% | -24.6% |
| G15.Q75.G67 | trend half | -26.2% | -29.3% | -23.7% | -31.1% | -23.6% | -26.1% |
| G15.Q75.G67 | none | -46.6% | -28.8% | -33.1% | -36.9% | -27.6% | -28.5% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -4.4% | -21.5% | -14.5% | -22.5% | -19.7% | -20.6% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -4.4% | -22.2% | -16.8% | -23.6% | -22.3% | -26.5% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -12.6% | -21.5% | -14.5% | -28.7% | -19.7% | -20.6% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -4.4% | -22.2% | -20.9% | -18.2% | -20.6% | -20.6% |
| G15.Q75.G67 | storm, V-shape 2x all | -4.4% | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -4.4% | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -4.4% | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm + V 1x all | -4.4% | -26.2% | -22.7% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm + V 2x top-quartile | -4.4% | -26.2% | -22.7% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm + V 2x all | -4.4% | -26.2% | -22.7% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm + V 3x top-quartile | -4.4% | -26.2% | -22.7% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -4.4% | -26.2% | -22.7% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm + V stop-sized all | -4.4% | -26.2% | -22.7% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -4.4% | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm + V 2x all, index exit | -4.4% | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -4.4% | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -4.4% | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -4.4% | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -4.4% | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm, 2x in V windows | -4.4% | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -4.4% | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -4.4% | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -4.4% | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -4.4% | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -4.4% | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -4.4% | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -4.4% | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -4.4% | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -4.4% | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -4.4% | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -4.4% | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | -4.4% | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | -4.4% | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | -4.4% | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | -4.4% | -26.2% | -23.1% | -23.6% | -26.9% | -28.5% |
| Db10.U75.Dn30 | storm | -4.4% | -24.4% | -25.7% | -21.5% | -28.8% | -27.0% |
| Db10.U75.Dn30 | storm [executed one close later] | -7.2% | -25.5% | -23.8% | -21.9% | -29.4% | -25.5% |
| Db10.U75.Dn30 | storm + trend half | -2.2% | -25.6% | -21.8% | -21.5% | -25.2% | -24.3% |
| Db10.U75.Dn30 | storm + trend out | 0.0% | -27.5% | -18.1% | -21.5% | -21.6% | -23.4% |
| Db10.U75.Dn30 | trend half | -29.4% | -27.4% | -26.6% | -28.7% | -25.6% | -24.3% |
| Db10.U75.Dn30 | none | -51.4% | -28.0% | -35.0% | -35.8% | -29.5% | -27.0% |
| Ab10.U75.An30 | storm | -4.4% | -24.0% | -23.7% | -21.8% | -26.4% | -26.2% |
| Ab10.U75.An30 | storm [executed one close later] | -7.2% | -25.1% | -22.1% | -22.0% | -28.2% | -24.9% |
| Ab10.U75.An30 | storm + trend half | -2.2% | -25.8% | -20.0% | -21.8% | -23.0% | -23.8% |
| Ab10.U75.An30 | storm + trend out | 0.0% | -28.3% | -16.4% | -21.8% | -19.7% | -23.2% |
| Ab10.U75.An30 | trend half | -29.4% | -27.6% | -25.2% | -29.0% | -23.5% | -23.8% |
| Ab10.U75.An30 | none | -51.4% | -27.6% | -33.7% | -34.6% | -27.3% | -26.2% |
| Db10x5.Q100x50.U75x50.Dn30 | storm | -4.4% | -23.5% | -25.7% | -21.7% | -26.4% | -27.0% |
| Db10x5.Q100x50.U75x50.Dn30 | storm [executed one close later] | -7.2% | -24.3% | -23.8% | -22.1% | -26.9% | -25.5% |
| Db10x5.Q100x50.U75x50.Dn30 | storm + trend half | -2.2% | -26.3% | -21.8% | -21.7% | -23.9% | -24.3% |
| Db10x5.Q100x50.U75x50.Dn30 | storm + trend out | 0.0% | -29.7% | -18.1% | -21.7% | -21.6% | -23.4% |
| Db10x5.Q100x50.U75x50.Dn30 | trend half | -28.6% | -28.0% | -26.6% | -27.8% | -24.3% | -24.3% |
| Db10x5.Q100x50.U75x50.Dn30 | none | -50.4% | -27.2% | -35.0% | -34.2% | -27.1% | -27.0% |
| Db10x3.Q100x33.U75x50.Dn30 | storm | -4.4% | -23.5% | -25.7% | -21.7% | -26.4% | -27.0% |
| Db10x3.Q100x33.U75x50.Dn30 | storm [executed one close later] | -7.2% | -24.3% | -23.8% | -22.1% | -26.9% | -25.5% |
| Db10x3.Q100x33.U75x50.Dn30 | storm + trend half | -2.2% | -26.3% | -21.8% | -21.7% | -23.9% | -24.3% |
| Db10x3.Q100x33.U75x50.Dn30 | storm + trend out | 0.0% | -29.7% | -18.1% | -21.7% | -21.6% | -23.4% |
| Db10x3.Q100x33.U75x50.Dn30 | trend half | -28.6% | -28.0% | -26.6% | -27.8% | -24.3% | -24.3% |
| Db10x3.Q100x33.U75x50.Dn30 | none | -50.4% | -27.2% | -35.0% | -34.2% | -27.1% | -27.0% |
| Db10x2.Q100x25.U75x33.Dn30 | storm | -4.4% | -23.5% | -25.7% | -21.7% | -26.4% | -27.0% |
| Db10x2.Q100x25.U75x33.Dn30 | storm [executed one close later] | -7.2% | -24.3% | -23.8% | -22.1% | -26.9% | -25.5% |
| Db10x2.Q100x25.U75x33.Dn30 | storm + trend half | -2.2% | -26.3% | -21.8% | -21.7% | -23.9% | -24.3% |
| Db10x2.Q100x25.U75x33.Dn30 | storm + trend out | 0.0% | -29.7% | -18.1% | -21.7% | -21.6% | -23.4% |
| Db10x2.Q100x25.U75x33.Dn30 | trend half | -28.6% | -28.0% | -26.6% | -27.8% | -24.3% | -24.3% |
| Db10x2.Q100x25.U75x33.Dn30 | none | -50.4% | -27.2% | -35.0% | -34.2% | -27.1% | -27.0% |
| Db8.Q75.Dn30 | storm | -4.4% | -26.7% | -26.4% | -24.5% | -28.2% | -28.5% |
| Db8.Q75.Dn30 | storm [executed one close later] | -7.2% | -27.8% | -24.5% | -24.5% | -28.5% | -27.4% |
| Db8.Q75.Dn30 | storm + trend half | -2.2% | -28.5% | -21.4% | -24.5% | -24.5% | -26.1% |
| Db8.Q75.Dn30 | storm + trend out | 0.0% | -31.0% | -16.3% | -24.5% | -20.9% | -24.6% |
| Db8.Q75.Dn30 | trend half | -27.3% | -29.8% | -26.0% | -29.9% | -24.8% | -26.1% |
| Db8.Q75.Dn30 | none | -48.2% | -29.3% | -35.5% | -33.9% | -28.8% | -28.5% |
| Db8x4.Q75x50.Dn30 | storm | -4.4% | -26.7% | -26.6% | -24.0% | -29.1% | -28.5% |
| Db8x4.Q75x50.Dn30 | storm [executed one close later] | -7.2% | -27.9% | -24.7% | -23.9% | -29.3% | -27.4% |
| Db8x4.Q75x50.Dn30 | storm + trend half | -2.2% | -28.5% | -21.6% | -24.0% | -25.3% | -26.1% |
| Db8x4.Q75x50.Dn30 | storm + trend out | 0.0% | -31.0% | -16.6% | -24.0% | -21.6% | -24.6% |
| Db8x4.Q75x50.Dn30 | trend half | -27.7% | -29.8% | -26.2% | -29.5% | -25.6% | -26.1% |
| Db8x4.Q75x50.Dn30 | none | -48.9% | -29.3% | -35.6% | -32.7% | -29.7% | -28.5% |
| exposure: storm (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.11 | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.52 | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.13 | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.16 | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -48.8% | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +45.0% | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.9% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 46; median capture 29%, median share of time held 40%, median round trips 7, median re-buy price vs the previous exit +26.0% (100% of re-entries above the exit price), median worst stock drawdown in the span -55% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 5 | 15% | +25288% | +7% | 1% | -48% | -16% | +67% | +370% |
| CSU.TO | 2009-05-08 → 2025-07-23 | 16.2 | 8 | 52% | +14338% | +1401% | 54% | -30% | +1% | +227% | +16% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 17 | 39% | +7747% | +18% | 4% | -69% | -28% | +37% | +26% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 7 | 41% | +5612% | +572% | 47% | -82% | -19% | +231% | +37% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 8 | 39% | +5097% | +533% | 47% | -85% | -23% | +191% | +26% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 13 | 46% | +4031% | +310% | 38% | -53% | -11% | +82% | +20% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 10 | 32% | +3268% | +115% | 22% | -64% | -17% | +97% | +19% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 4 | 22% | +2777% | -3% | -1% | -66% | -15% | +13% | +239% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 12 | 28% | +2740% | -36% | -13% | -54% | -18% | +42% | +20% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 9 | 28% | +2436% | +144% | 28% | -66% | -22% | +67% | +21% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 2 | 15% | +2059% | -11% | -4% | -73% | -34% | +34% | +2335% |
| AXON | 2015-01-05 → 2025-03-05 | 10.2 | 7 | 30% | +1982% | +72% | 18% | -59% | -18% | +45% | +11% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 14 | 46% | +1826% | +96% | 23% | -51% | -19% | +83% | +17% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 57% | +1578% | +245% | 44% | -51% | -14% | +104% | +17% |
| FPH.NZ | 2009-08-05 → 2021-02-05 | 11.5 | 2 | 18% | +1484% | +134% | 31% | -36% | +8% | +117% | +577% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 3 | 37% | +1471% | +318% | 52% | -61% | +5% | +177% | +171% |
| NOVO-B.CO | 2010-12-30 → 2024-09-24 | 13.7 | 2 | 12% | +1367% | +31% | 10% | -46% | -4% | +36% | +1021% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 50% | +1331% | +50% | 15% | -48% | -14% | +46% | +50% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 4 | 10% | +1250% | -2% | -1% | -58% | -9% | +23% | +83% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 7 | 46% | +1178% | +265% | 51% | -48% | -14% | +105% | +27% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 3 | 14% | +1130% | +18% | 7% | -56% | -4% | +14% | +516% |
| FIX | 2023-06-15 → 2026-08-07 | 3.1 | 3 | 89% | +953% | +586% | 82% | -46% | -5% | +240% | +24% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 51; median capture 41%, median share of time held 45%, median round trips 8, median re-buy price vs the previous exit +20.4% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 7 | 20% | +25288% | +9% | 2% | -48% | -17% | +67% | +32% |
| CSU.TO | 2009-05-08 → 2025-07-23 | 16.2 | 13 | 74% | +14338% | +2410% | 65% | -30% | -19% | +227% | +14% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 20 | 45% | +7747% | +17% | 4% | -69% | -28% | +37% | +18% |
| NFLX | 2010-02-03 → 2022-01-05 | 11.9 | 8 | 43% | +6313% | +485% | 42% | -82% | -21% | +231% | +34% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 9 | 45% | +5097% | +692% | 52% | -85% | -23% | +191% | +21% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 15 | 52% | +4031% | +415% | 44% | -53% | -11% | +82% | +15% |
| BKNG | 2008-05-30 → 2025-10-02 | 17.3 | 15 | 41% | +3990% | +159% | 26% | -66% | -22% | +67% | +19% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 11 | 34% | +3268% | +96% | 19% | -64% | -17% | +97% | +18% |
| TDG | 2008-01-03 → 2021-08-18 | 13.6 | 8 | 67% | +2931% | +861% | 66% | -63% | -10% | +255% | +12% |
| PANW | 2014-02-07 → 2026-11-12 | 12.8 | 11 | 44% | +2844% | +159% | 28% | -48% | -16% | +105% | +24% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 8 | 32% | +2783% | +73% | 16% | -59% | -18% | +45% | +15% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 4 | 22% | +2777% | -3% | -1% | -66% | -15% | +13% | +239% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 14 | 36% | +2740% | -24% | -8% | -54% | -18% | +42% | +20% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 2 | 15% | +2059% | -11% | -4% | -73% | -34% | +34% | +2335% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 48% | +1826% | +69% | 18% | -51% | -19% | +83% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| HEI | 2011-12-02 → 2026-12-31 | 15.1 | 11 | 45% | +1784% | +274% | 45% | -58% | -14% | +147% | +14% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +232% | 43% | -51% | -14% | +104% | +12% |
| ASML.AS | 2012-02-14 → 2024-07-30 | 12.5 | 4 | 17% | +1577% | +19% | 6% | -56% | -4% | +14% | +35% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 6 | 24% | +1555% | +105% | 25% | -64% | -9% | +55% | +16% |
| FPH.NZ | 2009-08-05 → 2021-02-05 | 11.5 | 2 | 18% | +1484% | +134% | 31% | -36% | +8% | +117% | +577% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 3 | 37% | +1471% | +318% | 52% | -61% | +5% | +177% | +171% |
| NOVO-B.CO | 2010-12-30 → 2024-09-24 | 13.7 | 3 | 20% | +1367% | +58% | 17% | -46% | -4% | +36% | +303% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 63; median capture 41%, median share of time held 58%, median round trips 4, median re-buy price vs the previous exit +50.3% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -11%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-12-31 | 16.4 | 3 | 27% | +26942% | +264% | 23% | -48% | -3% | +129% | +764% |
| CSU.TO | 2009-05-08 → 2025-08-29 | 16.3 | 3 | 71% | +13319% | +4194% | 77% | -30% | +1% | +2176% | +90% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 4 | 77% | +9097% | +2409% | 71% | -64% | -9% | +766% | +35% |
| TDG | 2008-01-03 → 2025-11-28 | 17.9 | 6 | 51% | +8125% | +573% | 43% | -63% | -18% | +264% | +22% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 13 | 70% | +7747% | +619% | 45% | -69% | -16% | +311% | +19% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 6 | 68% | +5612% | +447% | 42% | -82% | -17% | +294% | +34% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 3 | 75% | +5097% | +1310% | 67% | -85% | +45% | +234% | +115% |
| AXON | 2013-08-20 → 2026-07-31 | 12.9 | 7 | 61% | +4755% | +156% | 24% | -60% | -44% | +67% | +54% |
| REGN | 2009-07-29 → 2024-10-09 | 15.2 | 9 | 43% | +4630% | +167% | 25% | -54% | -18% | +354% | +30% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 63% | +4069% | +1421% | 73% | -52% | -27% | +574% | +72% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 7 | 60% | +4031% | +1253% | 70% | -53% | -7% | +771% | +15% |
| NVDA | 2017-05-16 → 2026-12-31 | 9.6 | 3 | 67% | +3894% | +203% | 30% | -66% | -14% | +210% | +266% |
| BKNG | 2008-05-30 → 2025-11-28 | 17.5 | 5 | 43% | +3606% | +852% | 62% | -66% | -22% | +886% | +17% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 5 | 60% | +3268% | +555% | 53% | -64% | -17% | +365% | +29% |
| NVMI.TA | 2016-05-11 → 2026-09-30 | 10.4 | 3 | 62% | +3206% | +183% | 30% | -52% | -10% | +139% | +243% |
| SMCI | 2012-01-19 → 2025-10-29 | 13.8 | 5 | 27% | +3046% | +557% | 55% | -85% | -11% | +159% | +35% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 2 | 26% | +2893% | +298% | 41% | -54% | +22% | +226% | +652% |
| CPRT | 2009-08-18 → 2025-03-05 | 15.5 | 3 | 37% | +2380% | +304% | 43% | -44% | -8% | +334% | +175% |
| ODFL | 2012-10-19 → 2024-01-31 | 11.3 | 2 | 35% | +1884% | +174% | 34% | -38% | +25% | +119% | +623% |
| HEI | 2011-11-03 → 2026-05-29 | 14.6 | 6 | 32% | +1852% | +25% | 7% | -58% | -26% | +63% | +83% |
| URI | 2012-12-24 → 2025-11-28 | 12.9 | 2 | 42% | +1771% | +220% | 40% | -64% | +49% | +115% | +485% |
| ULTA | 2010-09-10 → 2023-06-30 | 12.8 | 6 | 58% | +1716% | +434% | 58% | -65% | -6% | +272% | +25% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 11 | 66% | +1668% | +439% | 59% | -70% | -9% | +175% | +16% |
| PANW | 2014-02-07 → 2025-11-26 | 11.8 | 6 | 73% | +1591% | +535% | 65% | -48% | -14% | +204% | +25% |
| META | 2013-08-15 → 2026-04-30 | 12.7 | 8 | 61% | +1587% | +210% | 40% | -77% | -15% | +134% | +25% |
| FTNT | 2010-11-23 → 2023-11-30 | 13.0 | 10 | 67% | +1572% | +366% | 55% | -51% | -14% | +77% | +10% |
| FTAI | 2019-11-05 → 2026-11-30 | 7.1 | 2 | 32% | +1523% | -28% | -12% | -73% | -34% | +9% | +2151% |
| NOW | 2014-01-14 → 2025-10-31 | 11.8 | 5 | 75% | +1495% | +687% | 74% | -51% | -14% | +574% | +17% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 5 | 61% | +1471% | +200% | 40% | -61% | -35% | +177% | +53% |
| MA | 2009-08-11 → 2020-06-30 | 10.9 | 3 | 31% | +1440% | +137% | 32% | -41% | +10% | +61% | +159% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 55; median capture 41%, median share of time held 53%, median round trips 5, median re-buy price vs the previous exit +34.2% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -11%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-12-31 | 16.4 | 3 | 24% | +26942% | +143% | 16% | -48% | -3% | +63% | +994% |
| CSU.TO | 2009-05-08 → 2025-08-29 | 16.3 | 3 | 71% | +13319% | +4194% | 77% | -30% | +1% | +2176% | +90% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 4 | 77% | +9097% | +2409% | 71% | -64% | -9% | +766% | +35% |
| TDG | 2008-01-03 → 2025-11-28 | 17.9 | 5 | 43% | +8125% | +585% | 44% | -63% | -10% | +264% | +14% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 13 | 70% | +7747% | +619% | 45% | -69% | -16% | +311% | +19% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 6 | 68% | +5612% | +447% | 42% | -82% | -17% | +294% | +34% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 4 | 70% | +5097% | +973% | 60% | -85% | +19% | +191% | +31% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 62% | +4069% | +1200% | 69% | -52% | -27% | +406% | +25% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 7 | 60% | +4031% | +1253% | 70% | -53% | -7% | +771% | +15% |
| BKNG | 2008-05-30 → 2025-04-09 | 16.9 | 5 | 40% | +3369% | +791% | 62% | -66% | -22% | +886% | +17% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 5 | 60% | +3268% | +555% | 53% | -64% | -17% | +365% | +29% |
| SMCI | 2012-01-19 → 2025-10-29 | 13.8 | 5 | 27% | +3046% | +557% | 55% | -85% | -11% | +159% | +35% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 2 | 26% | +2893% | +298% | 41% | -54% | +22% | +226% | +652% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 8 | 38% | +2740% | +34% | 9% | -54% | -18% | +155% | +20% |
| NVDA | 2017-12-27 → 2026-12-31 | 9.0 | 3 | 51% | +2664% | -41% | -16% | -66% | -35% | +14% | +608% |
| AXON | 2015-01-05 → 2026-07-31 | 11.6 | 7 | 56% | +1954% | +8% | 3% | -60% | -44% | +67% | +54% |
| HEI | 2011-12-02 → 2026-05-29 | 14.5 | 5 | 15% | +1861% | -23% | -9% | -58% | -26% | +23% | +64% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 13 | 59% | +1668% | +370% | 54% | -70% | -9% | +142% | +12% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| ODFL | 2013-01-08 → 2023-12-12 | 10.9 | 2 | 33% | +1576% | +132% | 30% | -38% | +23% | +89% | +623% |
| FTNT | 2010-11-23 → 2023-11-30 | 13.0 | 12 | 57% | +1572% | +154% | 33% | -51% | -19% | +77% | +17% |
| FTAI | 2019-11-05 → 2026-11-30 | 7.1 | 2 | 32% | +1523% | -28% | -12% | -73% | -34% | +9% | +2151% |
| URI | 2012-12-24 → 2024-12-31 | 12.0 | 5 | 22% | +1503% | +36% | 11% | -64% | -9% | +42% | +48% |
| NOW | 2014-01-14 → 2025-10-31 | 11.8 | 5 | 75% | +1495% | +687% | 74% | -51% | -14% | +574% | +17% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 5 | 61% | +1471% | +200% | 40% | -61% | -35% | +177% | +53% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 8 | 41% | +1443% | +208% | 41% | -48% | -16% | +105% | +28% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 70% | +1303% | +567% | 72% | -58% | -16% | +173% | +22% |
| TSLA | 2014-02-13 → 2023-01-31 | 9.0 | 3 | 53% | +1202% | +191% | 42% | -74% | -5% | +221% | +114% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 5 | 81% | +1153% | +411% | 64% | -47% | -8% | +140% | +27% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 53; median capture 33%, median share of time held 46%, median round trips 6, median re-buy price vs the previous exit +27.2% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 4 | 16% | +25288% | +32% | 5% | -48% | -12% | +74% | +707% |
| CSU.TO | 2009-05-08 → 2025-07-23 | 16.2 | 6 | 57% | +14338% | +2159% | 63% | -30% | +1% | +983% | +13% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 57% | +9097% | +1129% | 55% | -64% | -11% | +382% | +35% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 17 | 45% | +7747% | +66% | 12% | -69% | -28% | +86% | +25% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 7 | 52% | +5612% | +168% | 24% | -82% | -17% | +130% | +41% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 5 | 51% | +5097% | +1591% | 72% | -85% | -23% | +449% | +27% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 9 | 52% | +4031% | +754% | 58% | -53% | -7% | +146% | +20% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 40% | +3634% | -46% | -17% | -66% | -27% | +13% | +230% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 22% | +3376% | +770% | 61% | -72% | +31% | +159% | +121% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 10 | 36% | +3268% | +99% | 20% | -64% | -17% | +139% | +20% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 8 | 39% | +2783% | +148% | 27% | -59% | -18% | +69% | +15% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 33% | +2740% | +25% | 7% | -54% | -18% | +97% | +14% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 33% | +2436% | +385% | 49% | -66% | -22% | +412% | +22% |
| FTAI | 2019-11-05 → 2026-04-30 | 6.5 | 3 | 22% | +2244% | -30% | -11% | -73% | -34% | +46% | +1100% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +94% | 23% | -77% | -20% | +74% | +22% |
| TSLA | 2014-02-13 → 2022-10-31 | 8.7 | 3 | 43% | +1610% | +352% | 53% | -61% | -5% | +322% | +100% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 10 | 58% | +1578% | +316% | 51% | -51% | -14% | +119% | +19% |
| FTNT | 2010-11-23 → 2023-11-30 | 13.0 | 12 | 57% | +1572% | +154% | 33% | -51% | -19% | +77% | +17% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 5 | 21% | +1555% | +73% | 20% | -64% | -9% | +75% | +48% |
| FPH.NZ | 2009-08-05 → 2021-02-05 | 11.5 | 2 | 18% | +1484% | +134% | 31% | -36% | +8% | +117% | +577% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 5 | 47% | +1471% | +244% | 45% | -61% | -11% | +177% | +40% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 62% | +1331% | +5% | 2% | -48% | -14% | +15% | +70% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 9 | 48% | +1303% | +215% | 43% | -58% | -16% | +108% | +28% |
| NOVO-B.CO | 2010-12-30 → 2024-09-30 | 13.8 | 2 | 12% | +1286% | +24% | 8% | -46% | -4% | +28% | +1021% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 4 | 10% | +1250% | -2% | -1% | -58% | -9% | +23% | +83% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| ODFL | 2013-09-25 → 2023-12-12 | 10.2 | 2 | 24% | +1205% | +95% | 26% | -38% | +23% | +59% | +571% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 7 | 46% | +1178% | +265% | 51% | -48% | -14% | +105% | +27% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 53; median capture 36%, median share of time held 45%, median round trips 6, median re-buy price vs the previous exit +31.8% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 4 | 16% | +25288% | +32% | 5% | -48% | -12% | +74% | +707% |
| CSU.TO | 2009-05-08 → 2025-07-23 | 16.2 | 6 | 57% | +14338% | +2159% | 63% | -30% | +1% | +983% | +13% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 56% | +9097% | +1146% | 56% | -64% | -11% | +389% | +35% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 17 | 45% | +7747% | +66% | 12% | -69% | -28% | +86% | +25% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 7 | 51% | +5612% | +452% | 42% | -82% | -17% | +173% | +41% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 5 | 51% | +5097% | +1462% | 70% | -85% | -23% | +407% | +32% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 9 | 52% | +4031% | +754% | 58% | -53% | -7% | +146% | +20% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 37% | +3634% | -31% | -10% | -66% | -16% | +13% | +228% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 22% | +3376% | +770% | 61% | -72% | +31% | +159% | +121% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 10 | 36% | +3268% | +99% | 20% | -64% | -17% | +139% | +20% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 9 | 38% | +2783% | +78% | 17% | -59% | -20% | +69% | +26% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 33% | +2740% | +25% | 7% | -54% | -18% | +97% | +14% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 33% | +2436% | +385% | 49% | -66% | -22% | +412% | +22% |
| FTAI | 2019-11-05 → 2026-04-30 | 6.5 | 3 | 16% | +2244% | -45% | -19% | -73% | -42% | +46% | +1119% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 39% | +1738% | +385% | 54% | -61% | -5% | +353% | +100% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +94% | 23% | -77% | -20% | +74% | +22% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 10 | 58% | +1578% | +316% | 51% | -51% | -14% | +119% | +19% |
| FTNT | 2010-11-23 → 2023-11-30 | 13.0 | 12 | 57% | +1572% | +154% | 33% | -51% | -19% | +77% | +17% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 5 | 21% | +1555% | +73% | 20% | -64% | -9% | +75% | +48% |
| FPH.NZ | 2009-08-05 → 2021-02-05 | 11.5 | 2 | 18% | +1484% | +134% | 31% | -36% | +8% | +117% | +577% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 5 | 42% | +1471% | +205% | 40% | -61% | -18% | +177% | +50% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 9 | 48% | +1303% | +160% | 36% | -58% | -16% | +108% | +28% |
| NOVO-B.CO | 2010-12-30 → 2024-09-30 | 13.8 | 2 | 12% | +1286% | +24% | 8% | -46% | -4% | +28% | +1021% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 4 | 10% | +1250% | -2% | -1% | -58% | -9% | +23% | +83% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| ODFL | 2013-09-25 → 2023-12-12 | 10.2 | 2 | 24% | +1205% | +95% | 26% | -38% | +23% | +59% | +571% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 7 | 46% | +1178% | +265% | 51% | -48% | -14% | +105% | +27% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 53; median capture 33%, median share of time held 46%, median round trips 6, median re-buy price vs the previous exit +32.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -55% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 4 | 16% | +25288% | +32% | 5% | -48% | -12% | +74% | +707% |
| CSU.TO | 2009-05-08 → 2025-07-23 | 16.2 | 7 | 53% | +14338% | +1642% | 57% | -30% | +1% | +429% | +17% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 56% | +9097% | +1146% | 56% | -64% | -11% | +389% | +35% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 17 | 44% | +7747% | +56% | 10% | -69% | -27% | +74% | +25% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 7 | 51% | +5612% | +452% | 42% | -82% | -17% | +173% | +41% |
| NVDA | 2017-05-16 → 2026-11-05 | 9.5 | 5 | 54% | +5296% | +359% | 38% | -66% | -15% | +151% | +86% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 4 | 55% | +5097% | +1953% | 76% | -85% | -23% | +690% | +32% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 7 | 50% | +4069% | +360% | 41% | -52% | -27% | +172% | +42% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 10 | 50% | +4031% | +822% | 60% | -53% | -11% | +175% | +11% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +747% | 60% | -72% | +27% | +159% | +125% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 9 | 35% | +3268% | +118% | 22% | -64% | -17% | +139% | +30% |
| AXON | 2014-01-14 → 2025-03-05 | 11.1 | 9 | 36% | +2860% | +1% | 0% | -59% | -27% | +45% | +20% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 35% | +2740% | +32% | 8% | -54% | -18% | +109% | +14% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 32% | +2436% | +434% | 52% | -66% | -22% | +464% | +20% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 14 | 50% | +1826% | +124% | 27% | -51% | -19% | +97% | +17% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 39% | +1738% | +385% | 54% | -61% | -5% | +353% | +100% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 13 | 55% | +1668% | +221% | 41% | -70% | -18% | +144% | +19% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 10 | 53% | +1626% | +77% | 20% | -77% | -20% | +71% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 57% | +1578% | +245% | 44% | -51% | -14% | +104% | +17% |
| FPH.NZ | 2009-08-05 → 2021-02-05 | 11.5 | 2 | 18% | +1484% | +134% | 31% | -36% | +8% | +117% | +577% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 5 | 42% | +1471% | +205% | 40% | -61% | -18% | +177% | +50% |
| XYZ | 2016-12-13 → 2021-11-30 | 5.0 | 5 | 58% | +1381% | +14% | 5% | -62% | -45% | +317% | +33% |
| NOVO-B.CO | 2010-12-30 → 2024-09-24 | 13.7 | 3 | 13% | +1367% | +32% | 10% | -46% | -4% | +36% | +439% |
| URI | 2012-12-24 → 2024-06-28 | 11.5 | 3 | 19% | +1365% | +70% | 20% | -64% | -9% | +101% | +234% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 9 | 48% | +1303% | +245% | 47% | -58% | -16% | +108% | +28% |
| HEI | 2011-11-03 → 2024-12-24 | 13.1 | 4 | 11% | +1244% | -3% | -1% | -58% | -9% | +23% | +83% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 7 | 51% | +1178% | +193% | 42% | -48% | -14% | +54% | +28% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 22, 2009: 32, 2010: 29, 2011: 32, 2012: 46, 2013: 37, 2014: 38, 2015: 47, 2016: 42, 2017: 39, 2018: 42, 2019: 43, 2020: 40, 2021: 47, 2022: 53, 2023: 35, 2024: 50, 2025: 56, 2026: 53. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| TDG | 2008-11-28 | 2025-10-31 | 103 | 2008, 2009, 2010, 2012, 2013, 2014, 2015, 2016, 2019, 2020, 2024, 2025 |
| AMZN | 2008-11-28 | 2021-04-30 | 99 | 2008, 2009, 2010, 2011, 2016, 2017, 2018, 2019, 2020, 2021 |
| CSU.TO | 2010-05-31 | 2025-07-31 | 98 | 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2024, 2025 |
| AXON | 2013-07-31 | 2026-06-30 | 87 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| MPWR | 2009-02-27 | 2025-01-31 | 80 | 2009, 2014, 2015, 2016, 2017, 2018, 2021, 2022, 2024, 2025 |
| MELI | 2010-12-31 | 2024-12-31 | 80 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| NVDA | 2017-04-28 | 2026-12-31 | 80 | 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026 |
| ANET | 2017-07-31 | 2026-12-31 | 78 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| NFLX | 2009-11-30 | 2019-12-31 | 76 | 2009, 2010, 2011, 2012, 2014, 2016, 2017, 2018, 2019 |
| SHOP.TO | 2017-12-29 | 2026-10-30 | 76 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| BKNG | 2008-11-28 | 2025-10-31 | 75 | 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2024, 2025 |
| CPRT | 2008-11-28 | 2025-01-31 | 74 | 2008, 2009, 2017, 2018, 2019, 2020, 2021, 2023, 2024, 2025 |
| 2382.HK | 2014-04-30 | 2021-11-30 | 70 | 2014, 2015, 2016, 2017, 2018, 2019, 2021 |
| URI | 2012-12-31 | 2025-10-31 | 70 | 2012, 2013, 2014, 2015, 2018, 2022, 2023, 2024, 2025 |
| DXCM | 2014-03-31 | 2022-03-31 | 69 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| AVGO | 2014-11-28 | 2026-12-31 | 67 | 2014, 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| REGN | 2011-10-31 | 2024-03-29 | 64 | 2011, 2012, 2013, 2014, 2015, 2016, 2023, 2024 |
| DOL.TO | 2012-07-31 | 2026-04-30 | 64 | 2012, 2013, 2014, 2016, 2017, 2018, 2023, 2024, 2025, 2026 |
| GMAB.CO | 2014-01-31 | 2022-02-28 | 63 | 2014, 2015, 2016, 2017, 2018, 2021, 2022 |
| ULTA | 2010-08-31 | 2023-05-31 | 62 | 2010, 2011, 2012, 2013, 2016, 2017, 2022, 2023 |
| NOW | 2015-04-30 | 2025-09-30 | 61 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| 0700.HK | 2014-02-28 | 2019-01-31 | 60 | 2014, 2015, 2016, 2017, 2018, 2019 |
| VEEV | 2017-03-31 | 2022-01-31 | 59 | 2017, 2018, 2019, 2020, 2021, 2022 |
| FTNT | 2012-06-29 | 2023-10-31 | 59 | 2012, 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| AAPL | 2008-11-28 | 2016-02-29 | 59 | 2008, 2009, 2010, 2011, 2012, 2013, 2015, 2016 |
| ADBE | 2017-02-28 | 2021-12-31 | 59 | 2017, 2018, 2019, 2020, 2021 |
| PANW | 2015-07-31 | 2025-07-31 | 58 | 2015, 2016, 2022, 2023, 2024, 2025 |
| REA.AX | 2010-01-29 | 2015-03-31 | 57 | 2010, 2011, 2012, 2013, 2014, 2015 |
| META | 2015-01-30 | 2026-03-31 | 55 | 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| ISRG | 2008-11-28 | 2025-07-31 | 53 | 2008, 2009, 2011, 2012, 2013, 2017, 2018, 2019, 2024, 2025 |
| NVMI.TA | 2017-12-29 | 2026-08-31 | 52 | 2017, 2018, 2019, 2021, 2022, 2025, 2026 |
| PME.AX | 2021-04-30 | 2026-04-30 | 51 | 2021, 2022, 2023, 2024, 2025, 2026 |
| GILD | 2008-11-28 | 2015-12-31 | 50 | 2008, 2009, 2010, 2013, 2014, 2015 |
| TSLA | 2013-12-31 | 2022-12-30 | 50 | 2013, 2014, 2015, 2020, 2021, 2022 |
| PWR | 2008-11-28 | 2026-12-31 | 50 | 2008, 2009, 2023, 2024, 2025, 2026 |
| KLAC | 2012-08-31 | 2023-08-31 | 49 | 2012, 2017, 2018, 2020, 2021, 2022, 2023 |
| ODFL | 2012-05-31 | 2023-12-29 | 48 | 2012, 2013, 2014, 2015, 2022, 2023 |
| ILMN | 2008-11-28 | 2019-09-30 | 46 | 2008, 2009, 2010, 2014, 2015, 2016, 2019 |
| HEI | 2011-09-30 | 2026-04-30 | 46 | 2011, 2012, 2017, 2018, 2019, 2020, 2026 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 17, 2009: 23, 2010: 20, 2011: 22, 2012: 27, 2013: 27, 2014: 29, 2015: 38, 2016: 33, 2017: 28, 2018: 34, 2019: 30, 2020: 24, 2021: 36, 2022: 35, 2023: 16, 2024: 28, 2025: 39, 2026: 39. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AMZN | 2008-11-28 | 2021-04-30 | 99 | 2008, 2009, 2010, 2011, 2016, 2017, 2018, 2019, 2020, 2021 |
| CSU.TO | 2010-05-31 | 2025-07-31 | 98 | 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2024, 2025 |
| MELI | 2010-12-31 | 2024-12-31 | 80 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| NFLX | 2009-11-30 | 2019-12-31 | 76 | 2009, 2010, 2011, 2012, 2014, 2016, 2017, 2018, 2019 |
| AXON | 2014-11-28 | 2026-06-30 | 71 | 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| 2382.HK | 2014-04-30 | 2021-11-30 | 70 | 2014, 2015, 2016, 2017, 2018, 2019, 2021 |
| DXCM | 2014-03-31 | 2022-03-31 | 69 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| SHOP.TO | 2018-10-31 | 2026-10-30 | 66 | 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| BKNG | 2008-11-28 | 2025-02-28 | 65 | 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2024, 2025 |
| NVDA | 2017-07-31 | 2026-12-31 | 64 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| TDG | 2012-01-31 | 2025-10-31 | 64 | 2012, 2013, 2014, 2015, 2016, 2025 |
| ANET | 2017-07-31 | 2026-12-31 | 63 | 2017, 2018, 2019, 2024, 2025, 2026 |
| AAPL | 2008-11-28 | 2016-02-29 | 59 | 2008, 2009, 2010, 2011, 2012, 2013, 2015, 2016 |
| NOW | 2015-07-31 | 2025-09-30 | 58 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| REA.AX | 2010-01-29 | 2015-03-31 | 57 | 2010, 2011, 2012, 2013, 2014, 2015 |
| VEEV | 2017-05-31 | 2022-01-31 | 57 | 2017, 2018, 2019, 2020, 2021, 2022 |
| AVGO | 2015-04-30 | 2026-12-31 | 56 | 2015, 2016, 2017, 2018, 2025, 2026 |
| ULTA | 2010-08-31 | 2017-09-29 | 55 | 2010, 2011, 2012, 2013, 2016, 2017 |
| PME.AX | 2021-04-30 | 2026-04-30 | 51 | 2021, 2022, 2023, 2024, 2025, 2026 |
| TSLA | 2013-12-31 | 2022-12-30 | 50 | 2013, 2014, 2015, 2020, 2021, 2022 |
| PWR | 2008-11-28 | 2026-12-31 | 50 | 2008, 2009, 2023, 2024, 2025, 2026 |
| ILMN | 2008-11-28 | 2019-09-30 | 46 | 2008, 2009, 2010, 2014, 2015, 2016, 2019 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| 0700.HK | 2015-04-30 | 2019-01-31 | 46 | 2015, 2016, 2017, 2018, 2019 |
| INCY | 2011-10-31 | 2026-12-31 | 45 | 2011, 2012, 2014, 2015, 2016, 2017, 2026 |
| NTRA | 2021-01-29 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| DOL.TO | 2013-05-31 | 2024-04-30 | 44 | 2013, 2014, 2016, 2017, 2018, 2023, 2024 |
| FTAI | 2018-06-29 | 2026-10-30 | 41 | 2018, 2024, 2025, 2026 |
| ADBE | 2018-03-30 | 2021-07-30 | 41 | 2018, 2019, 2020, 2021 |
| REGN | 2012-12-31 | 2016-03-31 | 40 | 2012, 2013, 2014, 2015, 2016 |
| UTHR | 2008-11-28 | 2015-11-30 | 40 | 2008, 2009, 2010, 2014, 2015 |
| MPWR | 2016-04-29 | 2022-11-30 | 39 | 2016, 2017, 2018, 2021, 2022 |
| TEAM | 2018-12-31 | 2022-02-28 | 39 | 2018, 2019, 2020, 2021, 2022 |
| SMCI | 2011-08-31 | 2025-08-29 | 38 | 2011, 2012, 2015, 2016, 2024, 2025 |
| TWLO | 2019-04-30 | 2022-04-29 | 37 | 2019, 2020, 2021, 2022 |
| ISRG | 2008-11-28 | 2025-06-30 | 37 | 2008, 2009, 2011, 2012, 2013, 2018, 2019, 2025 |
| XYZ | 2018-10-31 | 2022-05-31 | 36 | 2018, 2019, 2020, 2021, 2022 |
| CPRT | 2009-04-30 | 2020-10-30 | 36 | 2009, 2017, 2018, 2019, 2020 |
| CNC | 2012-04-30 | 2016-12-30 | 36 | 2012, 2013, 2014, 2015, 2016 |
| CCL-B.TO | 2015-01-30 | 2017-11-30 | 35 | 2015, 2016, 2017 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 10, 2009: 17, 2010: 15, 2011: 14, 2012: 16, 2013: 20, 2014: 19, 2015: 21, 2016: 21, 2017: 19, 2018: 20, 2019: 14, 2020: 17, 2021: 17, 2022: 19, 2023: 16, 2024: 21, 2025: 19, 2026: 16. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| CSU.TO | 2010-06-30 | 2016-08-31 | 51 | 2010, 2011, 2012, 2013, 2014, 2015, 2016 |
| BKNG | 2008-11-28 | 2012-11-30 | 47 | 2008, 2009, 2010, 2011, 2012 |
| DXCM | 2014-03-31 | 2021-06-30 | 45 | 2014, 2015, 2016, 2019, 2020, 2021 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 44 | 2014, 2015, 2016, 2017, 2018 |
| NFLX | 2009-11-30 | 2019-04-30 | 44 | 2009, 2010, 2011, 2014, 2016, 2017, 2018, 2019 |
| ULTA | 2010-08-31 | 2017-02-28 | 40 | 2010, 2011, 2012, 2013, 2016, 2017 |
| AMZN | 2008-12-31 | 2018-09-28 | 39 | 2008, 2009, 2010, 2011, 2016, 2017, 2018 |
| SHOP.TO | 2018-10-31 | 2021-12-31 | 39 | 2018, 2019, 2020, 2021 |
| TSLA | 2013-12-31 | 2022-09-30 | 38 | 2013, 2014, 2015, 2020, 2021, 2022 |
| NVDA | 2017-07-31 | 2025-09-30 | 37 | 2017, 2018, 2021, 2022, 2024, 2025 |
| REA.AX | 2010-01-29 | 2014-08-29 | 36 | 2010, 2011, 2013, 2014 |
| FIX | 2023-03-31 | 2026-11-30 | 35 | 2023, 2024, 2025, 2026 |
| AAPL | 2008-11-28 | 2012-11-30 | 34 | 2008, 2009, 2010, 2011, 2012 |
| VEEV | 2017-05-31 | 2020-11-30 | 32 | 2017, 2018, 2019, 2020 |
| MELI | 2010-12-31 | 2021-03-31 | 31 | 2010, 2011, 2017, 2018, 2019, 2020, 2021 |
| AXON | 2014-12-31 | 2025-06-30 | 28 | 2014, 2015, 2018, 2019, 2020, 2024, 2025 |
| HTHT | 2016-12-30 | 2019-03-29 | 27 | 2016, 2017, 2018, 2019 |
| ANET | 2017-08-31 | 2024-12-31 | 27 | 2017, 2018, 2024 |
| FTAI | 2024-01-31 | 2026-03-31 | 26 | 2024, 2025, 2026 |
| ILMN | 2008-12-31 | 2015-08-31 | 25 | 2008, 2009, 2014, 2015 |
| PLTR | 2024-10-31 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| FTNT | 2021-12-31 | 2023-10-31 | 23 | 2021, 2022, 2023 |
| TWLO | 2019-04-30 | 2021-04-30 | 22 | 2019, 2020, 2021 |
| NOW | 2018-09-28 | 2020-10-30 | 22 | 2018, 2019, 2020 |
| PME.AX | 2022-06-30 | 2025-07-31 | 22 | 2022, 2023, 2024, 2025 |
| AVGO | 2015-04-30 | 2017-10-31 | 22 | 2015, 2016, 2017 |
| TEAM | 2018-12-31 | 2021-10-29 | 20 | 2018, 2019, 2020, 2021 |
| CMG | 2010-12-31 | 2012-06-29 | 19 | 2010, 2011, 2012 |
| TDG | 2012-04-30 | 2014-02-28 | 19 | 2012, 2013, 2014 |
| XYZ | 2018-10-31 | 2021-11-30 | 19 | 2018, 2019, 2021 |
| TFII.TO | 2012-07-31 | 2023-03-31 | 18 | 2012, 2013, 2022, 2023 |
| CRDO | 2025-05-30 | 2026-10-30 | 18 | 2025, 2026 |
| CCL-B.TO | 2015-09-30 | 2017-06-30 | 18 | 2015, 2016, 2017 |
| REGN | 2012-12-31 | 2015-01-30 | 18 | 2012, 2013, 2014, 2015 |
| WTC.AX | 2022-05-31 | 2023-10-31 | 17 | 2022, 2023 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| SE | 2020-12-31 | 2025-08-29 | 17 | 2020, 2021, 2022, 2025 |
| INCY | 2014-08-29 | 2016-07-29 | 17 | 2014, 2015, 2016 |
| ESLT.TA | 2008-11-28 | 2026-12-31 | 16 | 2008, 2009, 2026 |
| CVNA | 2020-07-31 | 2022-02-28 | 16 | 2020, 2021, 2022 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 10, 2009: 17, 2010: 15, 2011: 14, 2012: 16, 2013: 20, 2014: 19, 2015: 21, 2016: 21, 2017: 19, 2018: 20, 2019: 14, 2020: 17, 2021: 17, 2022: 19, 2023: 16, 2024: 21, 2025: 19, 2026: 16. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| CSU.TO | 2010-06-30 | 2016-08-31 | 51 | 2010, 2011, 2012, 2013, 2014, 2015, 2016 |
| BKNG | 2008-11-28 | 2012-11-30 | 47 | 2008, 2009, 2010, 2011, 2012 |
| DXCM | 2014-03-31 | 2021-06-30 | 45 | 2014, 2015, 2016, 2019, 2020, 2021 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 44 | 2014, 2015, 2016, 2017, 2018 |
| NFLX | 2009-11-30 | 2019-04-30 | 44 | 2009, 2010, 2011, 2014, 2016, 2017, 2018, 2019 |
| ULTA | 2010-08-31 | 2017-02-28 | 40 | 2010, 2011, 2012, 2013, 2016, 2017 |
| AMZN | 2008-12-31 | 2018-09-28 | 39 | 2008, 2009, 2010, 2011, 2016, 2017, 2018 |
| SHOP.TO | 2018-10-31 | 2021-12-31 | 39 | 2018, 2019, 2020, 2021 |
| TSLA | 2013-12-31 | 2022-09-30 | 38 | 2013, 2014, 2015, 2020, 2021, 2022 |
| NVDA | 2017-07-31 | 2025-09-30 | 37 | 2017, 2018, 2021, 2022, 2024, 2025 |
| REA.AX | 2010-01-29 | 2014-08-29 | 36 | 2010, 2011, 2013, 2014 |
| FIX | 2023-03-31 | 2026-11-30 | 35 | 2023, 2024, 2025, 2026 |
| AAPL | 2008-11-28 | 2012-11-30 | 34 | 2008, 2009, 2010, 2011, 2012 |
| VEEV | 2017-05-31 | 2020-11-30 | 32 | 2017, 2018, 2019, 2020 |
| MELI | 2010-12-31 | 2021-03-31 | 31 | 2010, 2011, 2017, 2018, 2019, 2020, 2021 |
| AXON | 2014-12-31 | 2025-06-30 | 28 | 2014, 2015, 2018, 2019, 2020, 2024, 2025 |
| HTHT | 2016-12-30 | 2019-03-29 | 27 | 2016, 2017, 2018, 2019 |
| ANET | 2017-08-31 | 2024-12-31 | 27 | 2017, 2018, 2024 |
| FTAI | 2024-01-31 | 2026-03-31 | 26 | 2024, 2025, 2026 |
| ILMN | 2008-12-31 | 2015-08-31 | 25 | 2008, 2009, 2014, 2015 |
| PLTR | 2024-10-31 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| FTNT | 2021-12-31 | 2023-10-31 | 23 | 2021, 2022, 2023 |
| TWLO | 2019-04-30 | 2021-04-30 | 22 | 2019, 2020, 2021 |
| NOW | 2018-09-28 | 2020-10-30 | 22 | 2018, 2019, 2020 |
| PME.AX | 2022-06-30 | 2025-07-31 | 22 | 2022, 2023, 2024, 2025 |
| AVGO | 2015-04-30 | 2017-10-31 | 22 | 2015, 2016, 2017 |
| TEAM | 2018-12-31 | 2021-10-29 | 20 | 2018, 2019, 2020, 2021 |
| CMG | 2010-12-31 | 2012-06-29 | 19 | 2010, 2011, 2012 |
| TDG | 2012-04-30 | 2014-02-28 | 19 | 2012, 2013, 2014 |
| XYZ | 2018-10-31 | 2021-11-30 | 19 | 2018, 2019, 2021 |
| TFII.TO | 2012-07-31 | 2023-03-31 | 18 | 2012, 2013, 2022, 2023 |
| CRDO | 2025-05-30 | 2026-10-30 | 18 | 2025, 2026 |
| CCL-B.TO | 2015-09-30 | 2017-06-30 | 18 | 2015, 2016, 2017 |
| REGN | 2012-12-31 | 2015-01-30 | 18 | 2012, 2013, 2014, 2015 |
| WTC.AX | 2022-05-31 | 2023-10-31 | 17 | 2022, 2023 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| SE | 2020-12-31 | 2025-08-29 | 17 | 2020, 2021, 2022, 2025 |
| INCY | 2014-08-29 | 2016-07-29 | 17 | 2014, 2015, 2016 |
| ESLT.TA | 2008-11-28 | 2026-12-31 | 16 | 2008, 2009, 2026 |
| CVNA | 2020-07-31 | 2022-02-28 | 16 | 2020, 2021, 2022 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 10, 2009: 22, 2010: 16, 2011: 19, 2012: 16, 2013: 18, 2014: 20, 2015: 19, 2016: 20, 2017: 19, 2018: 21, 2019: 17, 2020: 17, 2021: 19, 2022: 26, 2023: 21, 2024: 22, 2025: 18, 2026: 15. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NVDA | 2017-04-28 | 2025-09-30 | 49 | 2017, 2018, 2021, 2022, 2023, 2024, 2025 |
| SHOP.TO | 2017-12-29 | 2021-12-31 | 49 | 2017, 2018, 2019, 2020, 2021 |
| NFLX | 2009-11-30 | 2019-04-30 | 44 | 2009, 2010, 2011, 2014, 2016, 2017, 2018, 2019 |
| BKNG | 2008-11-28 | 2012-06-29 | 42 | 2008, 2009, 2010, 2011, 2012 |
| ULTA | 2010-09-30 | 2023-04-28 | 42 | 2010, 2011, 2012, 2013, 2016, 2017, 2022, 2023 |
| DXCM | 2014-03-31 | 2020-09-30 | 41 | 2014, 2015, 2016, 2019, 2020 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 40 | 2014, 2015, 2016, 2017, 2018 |
| GMAB.CO | 2014-01-31 | 2017-09-29 | 39 | 2014, 2015, 2016, 2017 |
| ANET | 2017-08-31 | 2024-07-31 | 39 | 2017, 2018, 2022, 2023, 2024 |
| TSLA | 2013-12-31 | 2022-09-30 | 38 | 2013, 2014, 2015, 2020, 2021, 2022 |
| FIX | 2023-03-31 | 2026-11-30 | 33 | 2023, 2024, 2025, 2026 |
| REA.AX | 2010-01-29 | 2014-05-30 | 32 | 2010, 2011, 2013, 2014 |
| AMZN | 2008-12-31 | 2017-05-31 | 30 | 2008, 2009, 2010, 2011, 2016, 2017 |
| REGN | 2011-10-31 | 2014-02-28 | 28 | 2011, 2012, 2013, 2014 |
| GILD | 2008-11-28 | 2014-10-31 | 27 | 2008, 2009, 2013, 2014 |
| HTHT | 2016-12-30 | 2019-03-29 | 27 | 2016, 2017, 2018, 2019 |
| AXON | 2013-08-30 | 2025-06-30 | 27 | 2013, 2014, 2015, 2019, 2020, 2024, 2025 |
| MELI | 2010-12-31 | 2021-02-26 | 26 | 2010, 2011, 2017, 2018, 2019, 2020, 2021 |
| CSU.TO | 2011-09-30 | 2016-05-31 | 26 | 2011, 2012, 2013, 2014, 2015, 2016 |
| PANW | 2015-07-31 | 2023-11-30 | 25 | 2015, 2016, 2022, 2023 |
| 6857.T | 2020-01-31 | 2026-12-31 | 24 | 2020, 2021, 2025, 2026 |
| ILMN | 2008-12-31 | 2015-08-31 | 24 | 2008, 2009, 2014, 2015 |
| AVGO | 2014-11-28 | 2016-10-31 | 24 | 2014, 2015, 2016 |
| PLTR | 2024-10-31 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| VEEV | 2017-05-31 | 2020-09-30 | 24 | 2017, 2018, 2019, 2020 |
| FTAI | 2023-12-29 | 2026-02-27 | 23 | 2023, 2024, 2025, 2026 |
| TEAM | 2018-09-28 | 2021-10-29 | 22 | 2018, 2019, 2020, 2021 |
| WTC.AX | 2018-11-30 | 2023-07-31 | 21 | 2018, 2019, 2022, 2023 |
| APP | 2024-11-29 | 2026-07-31 | 21 | 2024, 2025, 2026 |
| TDG | 2008-11-28 | 2020-02-28 | 20 | 2008, 2009, 2010, 2012, 2013, 2020 |
| TWLO | 2019-04-30 | 2020-11-30 | 20 | 2019, 2020 |
| MNST | 2012-01-31 | 2016-06-30 | 20 | 2012, 2015, 2016 |
| FTNT | 2012-06-29 | 2023-03-31 | 20 | 2012, 2019, 2020, 2021, 2022, 2023 |
| ALL.AX | 2016-05-31 | 2018-01-31 | 20 | 2016, 2017, 2018 |
| URI | 2013-03-29 | 2024-05-31 | 19 | 2013, 2014, 2023, 2024 |
| CRDO | 2025-02-28 | 2026-10-30 | 19 | 2025, 2026 |
| DOL.TO | 2012-07-31 | 2023-11-30 | 17 | 2012, 2013, 2023 |
| CMG | 2010-12-31 | 2012-06-29 | 17 | 2010, 2011, 2012 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| FFIV | 2010-03-31 | 2011-11-30 | 16 | 2010, 2011 |

**Stock-level V-shape channel** (the storm rule's credit gate — HY OAS +1.5 points since the index peak, then 5% under its 1-month high — with each stock's own confirmation, stop and exit; a fall of 25%+ from the stock's own peak; one trade per stock per episode). Leverage variants: 1x all; 2x on the list's quality top quartile; 2x all; 3x top quartile; 3x top quartile + 2x rest; stop-sized (3x if the stop is within 5%, else 2x).

Episodes for G15.Q75.G67 (names on the list at entry; returns unlevered, per trade):

| Episode (index peak) | Trades | via third / double bottom | Median fall | Median stop gap | Win rate | Avg return | Median return | Stopped | Exit at peak | Kept on at 1x after | Top-quartile names | Median days |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018-08-29 | 19 | 10 / 9 | 41% | 6.8% | 58% | +14.9% | +15.8% | 8 | 10 | 7 | 4 | 93 |
| 2020-02-19 | 28 | 23 / 5 | 38% | 6.2% | 61% | +19.8% | +21.5% | 11 | 17 | 8 | 6 | 21 |
| 2025-02-19 | 28 | 21 / 7 | 42% | 4.3% | 54% | +21.9% | +20.8% | 13 | 15 | 12 | 8 | 50 |

The trades, G15.Q75.G67 (multiplier under '2x top-quartile'):

| Episode | Ticker | Stock peak (date) | Low (date) | Fall | Via | Entry (date, price) | Stop gap | Exit (date, price) | Reason | Return | Top quartile | Mult |
|---|---|---|---|---:|---|---|---:|---|---|---:|---|---:|
| 2018-08-29 | ZS | 47.26 (2018-08-27) | 32.25 (2018-11-20) | 32% | third | 2019-01-04, 41.77 | 10.8% | 2019-01-31, 48.37 | peak | +15.8% |  | 1x |
| 2018-08-29 | PANW | 38.54 (2018-08-29) | 27.24 (2018-11-19) | 29% | db | 2019-01-04, 30.73 | 7.8% | 2019-02-25, 38.98 | peak | +26.8% | yes | 2x |
| 2018-08-29 | GMAB.CO | 235.06 (2017-09-08) | 121.07 (2018-10-25) | 48% | third | 2019-01-07, 167.25 | 4.9% | 2019-01-15, 158.86 | stop | -5.0% |  | 1x |
| 2018-08-29 | MPWR | 139.97 (2018-08-29) | 97.79 (2018-10-24) | 30% | db | 2019-01-07, 109.23 | 8.4% | 2019-04-10, 140.51 | peak | +28.6% |  | 1x |
| 2018-08-29 | AMZN | 99.90 (2018-08-29) | 67.20 (2018-12-24) | 33% | third | 2019-01-07, 81.48 | 4.1% | 2019-07-10, 100.87 | peak | +23.8% |  | 1x |
| 2018-08-29 | NFLX | 41.90 (2018-07-09) | 23.39 (2018-12-24) | 44% | third | 2019-01-07, 31.53 | 6.3% | 2019-08-23, 29.14 | stop | -7.6% |  | 1x |
| 2018-08-29 | XYZ | 85.70 (2018-08-29) | 50.72 (2018-12-24) | 41% | db | 2019-01-07, 60.72 | 13.7% | 2020-01-07, 64.59 | time | +6.4% |  | 1x |
| 2018-08-29 | WTC.AX | 17.07 (2018-08-23) | 10.78 (2018-11-13) | 37% | db | 2019-01-08, 12.60 | 14.1% | 2019-06-06, 17.99 | peak | +42.7% | yes | 2x |
| 2018-08-29 | MCHP | 43.78 (2018-06-06) | 26.09 (2018-10-24) | 40% | third | 2019-01-10, 32.77 | 2.4% | 2019-01-14, 31.76 | stop | -3.1% |  | 1x |
| 2018-08-29 | 0700.HK | 53.12 (2018-01-23) | 28.20 (2018-10-30) | 47% | third | 2019-01-10, 36.82 | 0.8% | 2019-01-14, 36.00 | stop | -2.2% |  | 1x |
| 2018-08-29 | REA.AX | 62.67 (2018-06-25) | 45.07 (2018-10-25) | 28% | db | 2019-01-16, 49.61 | 6.8% | 2019-07-01, 63.01 | peak | +27.0% |  | 1x |
| 2018-08-29 | P | 26.56 (2018-08-24) | 14.80 (2018-12-24) | 44% | db | 2019-01-18, 17.77 | 13.2% | 2019-06-27, 15.35 | stop | -13.6% |  | 1x |
| 2018-08-29 | CVNA | 12.61 (2018-08-29) | 5.97 (2018-12-21) | 53% | db | 2019-01-24, 7.68 | 21.4% | 2019-04-11, 12.71 | peak | +65.5% |  | 1x |
| 2018-08-29 | 000660.KS | 78.79 (2018-05-23) | 46.13 (2018-12-20) | 41% | db | 2019-01-24, 57.06 | 17.9% | 2020-01-13, 79.97 | peak | +40.1% | yes | 2x |
| 2018-08-29 | COHR | 52.95 (2018-01-19) | 29.58 (2018-12-24) | 44% | db | 2019-01-31, 37.96 | 21.7% | 2019-11-14, 29.25 | stop | -22.9% |  | 1x |
| 2018-08-29 | META | 215.27 (2018-07-25) | 122.79 (2018-12-24) | 43% | third | 2019-02-01, 164.01 | 6.3% | 2020-01-09, 216.06 | peak | +31.7% |  | 1x |
| 2018-08-29 | ALL.AX | 21.56 (2018-07-30) | 13.19 (2018-12-24) | 39% | third | 2019-02-07, 16.07 | 0.5% | 2019-02-08, 15.59 | stop | -3.0% | yes | 2x |
| 2018-08-29 | ANET | 19.29 (2018-08-24) | 11.81 (2018-12-24) | 39% | third | 2019-02-12, 14.90 | 4.0% | 2019-03-21, 19.69 | peak | +32.1% |  | 1x |
| 2018-08-29 | 2382.HK | 20.59 (2018-06-12) | 7.32 (2019-01-03) | 64% | third | 2019-04-05, 11.86 | 1.0% | 2019-04-16, 11.73 | stop | -1.0% |  | 1x |
| 2020-02-19 | PDD | 43.53 (2019-11-05) | 31.77 (2020-03-18) | 27% | third | 2020-03-25, 37.26 | 4.2% | 2020-03-27, 35.32 | stop | -5.2% |  | 1x |
| 2020-02-19 | SHOP.TO | 54.22 (2020-02-19) | 33.23 (2020-03-16) | 39% | third | 2020-03-25, 43.94 | 8.5% | 2020-04-01, 38.80 | stop | -11.7% |  | 1x |
| 2020-02-19 | MDB | 180.09 (2020-02-19) | 98.97 (2020-03-16) | 45% | third | 2020-03-25, 134.30 | 6.2% | 2020-04-02, 125.08 | stop | -6.9% |  | 1x |
| 2020-02-19 | FTNT | 24.27 (2020-02-06) | 15.14 (2020-03-16) | 38% | third | 2020-03-25, 19.39 | 6.2% | 2020-05-07, 27.02 | peak | +39.4% | yes | 2x |
| 2020-02-19 | ZS | 88.21 (2019-07-26) | 39.50 (2020-03-12) | 55% | third | 2020-03-25, 59.13 | 5.7% | 2020-05-29, 98.09 | peak | +65.9% |  | 1x |
| 2020-02-19 | 2382.HK | 17.69 (2020-01-13) | 11.23 (2020-03-18) | 37% | db | 2020-03-25, 13.32 | 12.7% | 2020-07-09, 18.07 | peak | +35.7% |  | 1x |
| 2020-02-19 | CVNA | 21.36 (2020-02-19) | 5.87 (2020-03-20) | 73% | third | 2020-03-26, 11.31 | 2.5% | 2020-03-27, 9.81 | stop | -13.3% |  | 1x |
| 2020-02-19 | SE | 51.20 (2020-02-19) | 38.00 (2020-03-20) | 26% | third | 2020-03-26, 45.74 | 7.3% | 2020-04-03, 42.10 | stop | -8.0% |  | 1x |
| 2020-02-19 | OKTA | 140.53 (2019-07-26) | 96.08 (2020-03-16) | 32% | third | 2020-03-26, 123.30 | 10.1% | 2020-04-15, 142.47 | peak | +15.5% |  | 1x |
| 2020-02-19 | DXCM | 74.00 (2020-02-18) | 47.79 (2020-03-18) | 35% | third | 2020-03-26, 62.55 | 9.6% | 2020-04-16, 76.57 | peak | +22.4% |  | 1x |
| 2020-02-19 | ADBE | 383.28 (2020-02-19) | 285.00 (2020-03-12) | 26% | db | 2020-03-26, 322.67 | 11.4% | 2020-05-20, 383.63 | peak | +18.9% |  | 1x |
| 2020-02-19 | VEEV | 175.65 (2019-07-11) | 120.93 (2020-03-16) | 31% | third | 2020-03-27, 145.55 | 4.4% | 2020-04-17, 181.12 | peak | +24.4% | yes | 2x |
| 2020-02-19 | IHG.L | 0.89 (2019-07-29) | 0.35 (2020-03-19) | 60% | third | 2020-03-31, 0.55 | 3.8% | 2020-04-01, 0.49 | stop | -10.1% |  | 1x |
| 2020-02-19 | GMAB.CO | 242.38 (2020-02-11) | 171.59 (2020-03-16) | 29% | third | 2020-03-31, 203.39 | 4.0% | 2020-05-01, 245.20 | peak | +20.6% | yes | 2x |
| 2020-02-19 | NTRA | 40.40 (2019-11-19) | 17.27 (2020-03-18) | 57% | third | 2020-03-31, 29.86 | 16.3% | 2020-05-07, 43.51 | peak | +45.7% |  | 1x |
| 2020-02-19 | 3690.HK | 14.67 (2020-01-15) | 9.33 (2020-03-19) | 36% | third | 2020-03-31, 12.08 | 8.0% | 2020-05-13, 15.24 | peak | +26.2% |  | 1x |
| 2020-02-19 | CSL.AX | 205.89 (2020-02-19) | 140.95 (2020-03-20) | 32% | third | 2020-03-31, 165.82 | 1.9% | 2020-11-16, 209.20 | peak | +26.2% |  | 1x |
| 2020-02-19 | WDAY | 224.30 (2019-07-11) | 113.87 (2020-03-18) | 49% | db | 2020-04-08, 142.11 | 18.3% | 2020-08-28, 243.88 | peak | +71.6% | yes | 2x |
| 2020-02-19 | FIX | 55.35 (2019-04-16) | 28.96 (2020-03-23) | 48% | db | 2020-04-09, 36.58 | 17.2% | 2020-04-20, 29.82 | stop | -18.5% |  | 1x |
| 2020-02-19 | META | 220.94 (2020-01-29) | 144.51 (2020-03-16) | 35% | third | 2020-04-09, 173.40 | 2.0% | 2020-04-21, 169.05 | stop | -2.5% |  | 1x |
| 2020-02-19 | XYZ | 85.24 (2020-02-19) | 38.09 (2020-03-20) | 55% | third | 2020-04-09, 59.21 | 9.1% | 2020-06-02, 88.00 | peak | +48.6% |  | 1x |
| 2020-02-19 | CRM | 188.73 (2020-02-19) | 121.63 (2020-03-16) | 36% | third | 2020-04-09, 151.23 | 4.8% | 2020-07-06, 193.47 | peak | +27.9% | yes | 2x |
| 2020-02-19 | ALL.AX | 23.20 (2020-01-17) | 8.07 (2020-03-23) | 65% | third | 2020-04-15, 14.02 | 6.5% | 2020-04-16, 12.90 | stop | -8.0% |  | 1x |
| 2020-02-19 | NOW | 71.54 (2020-02-19) | 49.91 (2020-04-03) | 30% | third | 2020-04-15, 59.18 | 3.5% | 2020-05-05, 74.13 | peak | +25.3% | yes | 2x |
| 2020-02-19 | INSM | 33.98 (2020-02-05) | 13.63 (2020-03-23) | 60% | db | 2020-04-17, 19.33 | 27.0% | 2020-09-16, 34.50 | peak | +78.5% |  | 1x |
| 2020-02-19 | P | 23.38 (2019-04-03) | 8.76 (2020-03-18) | 63% | third | 2020-04-27, 14.24 | 4.3% | 2020-05-01, 13.37 | stop | -6.1% |  | 1x |
| 2020-02-19 | WTC.AX | 25.83 (2019-09-09) | 5.99 (2020-03-19) | 77% | third | 2020-05-08, 12.74 | 1.1% | 2020-05-12, 12.37 | stop | -2.9% |  | 1x |
| 2020-02-19 | FUTU | 17.90 (2019-04-01) | 8.02 (2020-03-23) | 55% | third | 2020-05-11, 11.83 | 4.3% | 2020-06-02, 18.22 | peak | +54.1% |  | 1x |
| 2025-02-19 | CRWD | 113.84 (2025-02-18) | 77.21 (2025-03-10) | 32% | third | 2025-04-11, 94.47 | 5.3% | 2025-05-23, 113.90 | peak | +20.6% |  | 1x |
| 2025-02-19 | NTRA | 177.00 (2025-02-05) | 132.23 (2025-04-08) | 25% | third | 2025-04-14, 148.45 | 0.9% | 2025-04-21, 142.23 | stop | -4.2% |  | 1x |
| 2025-02-19 | PLTR | 124.62 (2025-02-18) | 74.01 (2025-04-04) | 41% | third | 2025-04-15, 98.40 | 7.6% | 2025-04-21, 90.80 | stop | -7.7% | yes | 2x |
| 2025-02-19 | ZS | 242.49 (2024-02-27) | 174.67 (2025-04-04) | 28% | third | 2025-04-15, 204.64 | 3.6% | 2025-04-21, 193.70 | stop | -5.3% |  | 1x |
| 2025-02-19 | RBLX | 75.47 (2025-02-05) | 51.22 (2025-04-08) | 32% | third | 2025-04-21, 59.91 | 1.0% | 2025-05-13, 77.02 | peak | +28.6% |  | 1x |
| 2025-02-19 | UBSG.SW | 33.35 (2025-01-29) | 24.13 (2025-04-09) | 28% | third | 2025-04-22, 27.74 | 1.9% | 2025-07-02, 33.73 | peak | +21.6% |  | 1x |
| 2025-02-19 | GRAB | 5.67 (2024-11-21) | 3.48 (2025-04-07) | 39% | third | 2025-04-23, 4.38 | 3.9% | 2025-09-12, 6.00 | peak | +37.0% |  | 1x |
| 2025-02-19 | HOOD | 65.28 (2025-02-14) | 34.17 (2025-04-08) | 48% | third | 2025-04-24, 48.15 | 7.5% | 2025-05-27, 66.02 | peak | +37.1% |  | 1x |
| 2025-02-19 | TEAM | 322.94 (2025-02-10) | 183.84 (2025-04-08) | 43% | db | 2025-04-24, 225.08 | 14.3% | 2025-06-20, 189.53 | stop | -15.8% |  | 1x |
| 2025-02-19 | NOW | 234.08 (2025-01-28) | 144.33 (2025-04-04) | 38% | db | 2025-04-24, 187.71 | 19.5% | 2026-01-02, 147.45 | stop | -21.4% |  | 1x |
| 2025-02-19 | SHOP.TO | 129.33 (2025-02-18) | 77.15 (2025-04-08) | 40% | third | 2025-04-25, 97.18 | 2.7% | 2025-05-06, 93.50 | stop | -3.8% |  | 1x |
| 2025-02-19 | ALNY | 300.55 (2024-10-16) | 224.32 (2025-04-08) | 25% | db | 2025-04-25, 251.56 | 10.0% | 2025-05-30, 304.56 | peak | +21.1% |  | 1x |
| 2025-02-19 | NVDA | 148.80 (2025-01-06) | 93.92 (2025-04-04) | 37% | db | 2025-04-25, 110.55 | 12.7% | 2025-06-25, 153.69 | peak | +39.0% | yes | 2x |
| 2025-02-19 | PME.AX | 187.49 (2025-02-19) | 105.29 (2025-04-07) | 44% | third | 2025-04-25, 133.38 | 0.5% | 2025-07-03, 201.16 | peak | +50.8% | yes | 2x |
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
| 2025-02-19 | PDD | 157.57 (2024-05-24) | 88.35 (2025-04-10) | 44% | third | 2025-05-13, 119.45 | 6.7% | 2025-05-27, 102.98 | stop | -13.8% | yes | 2x |
| 2025-02-19 | WTC.AX | 94.29 (2024-10-01) | 45.49 (2025-04-07) | 52% | third | 2025-05-13, 64.85 | 4.8% | 2025-09-03, 61.37 | stop | -5.4% |  | 1x |
| 2025-02-19 | UTHR | 410.00 (2024-11-08) | 278.89 (2025-04-10) | 32% | third | 2025-06-03, 324.20 | 0.5% | 2025-06-05, 319.71 | stop | -1.4% |  | 1x |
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
| SMCI | 2023 | 2008-01-31 | 2014-05-30 | +5426% |
| PLTR | 2024 | 2023-05-31 | 2023-05-31 | +1347% |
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
| CVNA | 2024 | 2018-11-30 | – |  |
| RDDT | 2025 | 2025-01-31 | 2025-12-31 | +13% |
| NET | 2020 | 2020-06-30 | 2020-09-30 | +916% |
| TTD | 2019 | not in universe/prices | | |
| ENPH | 2020 | not in universe/prices | | |
| CELH | 2023 | not in universe/prices | | |
| DECK | 2023 | not in universe/prices | | |
| ORLY | 2015 | 2009-08-31 | 2010-04-30 | +3209% |
| MA | 2015 | 2007-12-31 | 2007-12-31 | +3409% |
| ADBE | 2016 | 2007-12-31 | 2012-01-31 | +2124% |
| ISRG | 2018 | 2007-12-31 | 2007-12-31 | +1601% |
| MSFT | 2016 | 2007-12-31 | 2007-12-31 | +2091% |

## 6. Data coverage

- FMP symbols requested: 722; with income statements: 721; with ≥ 40 quarters (10y): 643; median first quarter: 1997-02-01; median earnings rows: 116
- Tickers with usable quarters: 721; median quarters per ticker: 118; earliest usable quarter overall: 1985-01-31

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
