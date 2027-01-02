# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-02 06:29 UTC · 229 month-ends 2007-12-31 → 2026-12-31 · 1734 tickers with prices · 635 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8063 | +0.8% | +2.4% | +5.0% | +10.2% | 53% | +22.2% | +2.0% |
| 2 | 8288 | +0.5% | +1.3% | +2.5% | +5.0% | 54% | +16.8% | -3.2% |
| 3 | 8381 | +0.4% | +1.1% | +2.4% | +5.1% | 54% | +16.9% | -3.1% |
| 4 | 8419 | +0.4% | +1.5% | +2.9% | +6.0% | 55% | +18.0% | -2.2% |
| 5 | 8390 | +0.6% | +1.7% | +3.0% | +6.6% | 57% | +18.5% | -1.7% |
| 6 | 8349 | +0.7% | +2.0% | +4.1% | +8.4% | 58% | +20.3% | +0.1% |
| 7 | 8301 | +0.7% | +2.2% | +4.3% | +9.1% | 58% | +21.0% | +0.8% |
| 8 | 8310 | +0.7% | +2.4% | +4.7% | +8.8% | 55% | +20.7% | +0.4% |
| 9 | 8216 | +0.7% | +2.0% | +4.8% | +10.1% | 58% | +21.9% | +1.9% |
| 10 | 8028 | +1.0% | +3.2% | +6.6% | +13.6% | 58% | +25.2% | +5.3% |

Top decile minus bottom decile, 12M excess return: **+3.3 pp**; rank correlation of decile vs 12M excess: **0.55**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 77653 | 14.4% | 3.4% | 5.2% |
| Score decile 10 | 7527 | 22.1% | 6.1% | 7.8% |
| Score decile 1 | 7585 | 16.5% | 5.3% | 6.4% |
| Score top quintile ∩ buy state | 5976 | 19.7% | 5.2% | 6.5% |
| Score top decile ∩ buy state | 3106 | 21.3% | 5.9% | 8.0% |
| Financials lane top decile ∩ buy state | 458 | 10.5% | 0.9% | 4.6% |
| Current gates proxy | 9661 | 16.7% | 4.8% | 9.6% |
| Inflection (buy state + accelerating growth) | 10805 | 16.4% | 4.2% | 5.2% |
| Score top quintile ∩ buy state OR Inflection | 13291 | 16.4% | 4.0% | 5.2% |
| Buy state, any score (all tickers) | 81792 | 14.3% | 3.7% | 7.0% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +15.8% / 62% (n=4660)
- 2020–22: +2.0% / 47% (n=1359)
- 2023–26: +16.9% / 56% (n=1508)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 125455 | +0.6% / +0.1% | 51% | +2.0% / +0.5% | 51% | +8.1% / +0.7% | 51% | +0.1% | +0.1% |
| Caution | 56140 | +0.2% / -0.1% | 50% | +0.5% / -0.3% | 49% | +2.6% / -1.6% | 47% | -0.1% | -1.7% |
| Ignition | 49 | +1.2% / +0.3% | 53% | +4.0% / +0.1% | 51% | +13.4% / -1.0% | 48% | +0.7% | +9.0% |
| Pullback-buy | 826 | +0.3% / -0.9% | 46% | +2.4% / -0.0% | 50% | +9.6% / -0.6% | 49% | +0.1% | +5.3% |
| Breakout | 11178 | +0.3% / -0.2% | 49% | +1.0% / -0.5% | 48% | +5.7% / -0.4% | 49% | -0.0% | +2.1% |
| Confirmed trend | 75290 | +0.4% / -0.0% | 50% | +1.2% / -0.1% | 50% | +5.8% / +0.1% | 50% | +0.2% | +2.1% |
| Base | 78158 | +0.1% / -0.1% | 49% | +0.3% / -0.4% | 48% | +2.3% / -1.1% | 48% | -0.2% | -1.3% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 4414 | +1.2% | +3.5% | +13.9% | 60% |
| Caution | 2539 | +0.6% | +2.2% | +10.8% | 56% |
| Pullback-buy | 46 | +2.4% | +3.3% | +7.3% | 68% |
| Breakout | 759 | +0.6% | +0.9% | +9.6% | 54% |
| Confirmed trend | 5457 | +0.9% | +2.8% | +12.6% | 58% |
| Base | 3090 | +0.6% | +1.8% | +9.0% | 58% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2007-12-31 → 2026-11-30 (228 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +17.0% | +26.2% | 0.71 | -29.8% | 48% | 3 |
| Financials lane: top quintile ∩ Buy state | +12.3% | +18.8% | 0.71 | -40.1% | 55% | 4 |
| Score top decile | +21.3% | +21.0% | 1.03 | -42.9% | 65% | 35 |
| Score top quintile ∩ Buy state | +17.9% | +21.2% | 0.89 | -54.9% | 63% | 28 |
| Score top decile ∩ Buy state | +19.7% | +22.0% | 0.94 | -49.3% | 64% | 15 |
| Score top decile ∩ Confirmed trend | +21.5% | +22.9% | 0.97 | -49.4% | 64% | 13 |
| Buy state only (all tickers) | +13.3% | +15.9% | 0.87 | -47.3% | 65% | 382 |
| Inflection (buy state + accelerating growth) | +16.8% | +18.4% | 0.94 | -45.7% | 61% | 50 |
| Score top quintile ∩ Buy state OR Inflection | +16.6% | +18.2% | 0.94 | -48.8% | 60% | 62 |
| Current gates proxy (beat≥2Q, rev≥20%) | +21.5% | +22.1% | 1.00 | -56.7% | 65% | 47 |
| 12-1 momentum top decile (all) | +20.0% | +20.9% | 0.98 | -53.7% | 69% | 151 |
| Scored universe (equal weight) | +17.3% | +17.6% | 1.00 | -44.4% | 66% | 361 |
| All tickers (equal weight) | +13.4% | +17.9% | 0.80 | -48.9% | 63% | 1515 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +22.6% | +19.9% | 1.13 | -25.3% | 58% | 15 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +24.4% | +20.9% | 1.16 | -28.3% | 59% | 13 |
| Score top decile + NDX storm-warning regime | +22.3% | +18.4% | 1.19 | -22.6% | 57% | 35 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +19.2% | +16.4% | 1.16 | -20.3% | 56% | 50 |
| Scored universe (equal weight) + NDX storm-warning regime | +18.0% | +14.3% | 1.24 | -18.9% | 60% | 361 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +23.0% | +19.9% | 1.15 | -23.7% | 59% | 15 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +24.8% | +20.9% | 1.17 | -25.6% | 59% | 13 |
| Score top decile + NDX storm-warning, all-or-nothing | +22.8% | +18.4% | 1.21 | -22.6% | 58% | 35 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +19.2% | +16.5% | 1.15 | -20.9% | 56% | 50 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +18.0% | +14.5% | 1.22 | -22.8% | 60% | 361 |
| S&P 500 | +8.7% | +15.6% | 0.62 | -47.5% | 63% |  |
| S&P 500 + NDX storm-warning regime | +11.0% | +12.7% | 0.89 | -19.1% | 57% |  |
| MSCI ACWI (ETF) | +8.1% | +16.5% | 0.55 | -51.7% | 62% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **3451** across 1359 tickers (838 episodes in names with fundamentals). Median gain 183%, median length 506 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 3451 | 90% | **68%** | 38% | 41% |
| Technical buy state (any) | with fundamentals | 838 | 90% | **69%** | 37% | 40% |
| Score top quintile | with fundamentals | 838 | 51% | **41%** | 33% |  |
| Score top quintile ∩ buy state | with fundamentals | 838 | 42% | **28%** | 16% | 33% |
| Current gates proxy | with fundamentals | 838 | 43% | **28%** | 19% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 838 | 77% | **52%** | 26% | 33% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 838 | 79% | **56%** | 28% | 34% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=3400): median drawdown from peak when the state first turned Caution/Exit **-19%**; median worst drawdown in the 12 months after the peak -40%; episodes with no Caution/Exit within the sample: 1%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2008 | 135 | 16% | 33% | 37% | 51% |
| 2009 | 70 | 11% | 39% | 40% | 54% |
| 2010 | 19 | 47% | 47% | 53% | 58% |
| 2011 | 20 | 30% | 60% | 65% | 70% |
| 2012 | 32 | 28% | 62% | 62% | 84% |
| 2013 | 14 | 64% | 86% | 86% | 100% |
| 2014 | 7 | 57% | 57% | 86% | 100% |
| 2015 | 8 | 50% | 75% | 75% | 75% |
| 2016 | 33 | 55% | 85% | 91% | 91% |
| 2017 | 23 | 57% | 74% | 87% | 91% |
| 2018 | 12 | 75% | 100% | 100% | 100% |
| 2019 | 31 | 58% | 81% | 90% | 94% |
| 2020 | 196 | 15% | 47% | 49% | 70% |
| 2021 | 7 | 0% | 0% | 0% | 14% |
| 2022 | 63 | 43% | 56% | 59% | 65% |
| 2023 | 45 | 38% | 76% | 76% | 82% |
| 2024 | 41 | 49% | 51% | 63% | 76% |
| 2025 | 71 | 20% | 55% | 56% | 80% |
| 2026 | 11 | 0% | 0% | 0% | 0% |

**The 25 largest episodes (names with fundamentals):**

| Ticker | Start | Peak | Gain | Score+state flag | Captured | Inflection flag | Captured | Union caught | Exit drawdown |
|---|---|---|---:|---|---:|---|---:|---|---:|
| ESLT.TA | 2010-05-24 | 2011-04-04 | +10170% | – |  | 2011-03-31 | 0% | no | -99% |
| SHOP.TO | 2016-01-13 | 2021-11-19 | +7789% | 2018-02-28 | 14% | 2016-07-31 | 63% | yes | -20% |
| SMCI | 2020-03-18 | 2024-03-13 | +7335% | 2022-08-31 | 24% | 2021-02-28 | 48% | yes | -34% |
| FIX | 2020-04-21 | 2026-06-22 | +7141% | 2021-01-31 | 52% | 2021-01-31 | 52% | yes | -25% |
| SNDK | 2025-02-13 | 2026-06-25 | +6386% | 2026-05-31 | 1% | 2026-01-30 | 5% | yes | -48% |
| VIPS | 2012-03-23 | 2015-04-10 | +5355% | 2013-03-31 | 17% | 2013-03-31 | 17% | yes | -26% |
| CLS.TO | 2022-10-06 | 2026-06-02 | +5036% | 2024-04-30 | 19% | 2023-07-31 | 41% | yes | -30% |
| VRT | 2022-06-30 | 2026-05-14 | +4496% | 2023-10-31 | 19% | 2023-04-30 | 54% | yes | -36% |
| APP | 2022-10-19 | 2025-09-30 | +4020% | 2024-02-29 | 27% | 2023-07-31 | 54% | yes | -34% |
| GMAB.CO | 2011-11-02 | 2017-09-08 | +3991% | 2013-11-29 | 12% | 2012-08-31 | 42% | yes | -14% |
| SE | 2018-05-09 | 2021-10-19 | +3449% | 2019-05-31 | 35% | 2019-02-28 | 47% | yes | -22% |
| CVNA | 2017-04-28 | 2021-08-10 | +3234% | – |  | 2018-04-30 | 41% | yes | -18% |
| RKLB | 2023-12-07 | 2026-05-27 | +3096% | 2025-12-31 | 4% | 2024-09-30 | 47% | yes | -32% |
| CRDO | 2023-02-17 | 2026-06-22 | +3035% | 2025-06-30 | 7% | 2024-02-29 | 43% | yes | -32% |
| BE | 2024-01-30 | 2026-06-22 | +2944% | 2025-10-31 | 5% | 2025-10-31 | 5% | yes | -40% |
| ATI | 2020-03-16 | 2026-08-17 | +2794% | – |  | 2020-12-31 | 46% | yes | -29% |
| PLTR | 2022-08-24 | 2025-11-03 | +2458% | 2023-05-31 | 53% | 2023-05-31 | 53% | yes | -29% |
| CRS | 2022-07-05 | 2026-07-06 | +2365% | 2023-10-31 | 38% | 2023-01-31 | 51% | yes | -37% |
| REGN | 2010-06-28 | 2015-08-05 | +2341% | 2012-10-31 | 14% | 2011-02-28 | 66% | yes | -21% |
| LITE | 2024-02-28 | 2026-10-06 | +2303% | 2026-09-30 | 1% | 2024-07-31 | 91% | yes | -26% |
| PWR | 2020-03-09 | 2026-05-06 | +2297% | – |  | 2020-10-30 | 51% | yes | -15% |
| TSLA | 2019-03-25 | 2021-11-04 | +2261% | 2020-10-30 | 10% | 2020-04-30 | 30% | yes | -24% |
| ARGX.BR | 2017-02-20 | 2021-02-11 | +2235% | – |  | 2020-05-31 | 4% | no | -27% |
| CVNA | 2022-09-27 | 2026-01-22 | +1827% | – |  | 2024-05-31 | 21% | yes | -30% |
| FUTU | 2019-08-14 | 2021-02-16 | +1810% | 2020-05-31 | 60% | 2020-05-31 | 60% | yes | -26% |
| TEAM | 2016-12-30 | 2021-10-29 | +1803% | 2017-04-30 | 68% | 2017-04-30 | 68% | yes | -17% |
| HOOD | 2023-05-19 | 2025-10-03 | +1655% | 2025-02-28 | 12% | 2023-07-31 | 64% | yes | -24% |
| TTWO | 2012-08-01 | 2018-08-29 | +1629% | 2013-05-31 | 44% | 2013-02-28 | 51% | yes | -19% |
| MPWR | 2011-09-28 | 2018-09-04 | +1494% | 2014-07-31 | 19% | 2012-03-30 | 50% | yes | -17% |
| 000660.KS | 2024-11-25 | 2026-06-22 | +1430% | 2025-06-30 | 56% | 2025-06-30 | 56% | yes | -37% |

## 7. Daily cadence — buy the day the confirmation prints (vs acting at month-ends)

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.


**Universe: core list + fintech add-on** (financials-lane names in the pooled growth top 5% with quality above the bottom quarter join the list; exclusions kept).

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +23.6% | -43.8% | 2026-11-23 | 1.03 | 1254 | 36% | +7.3% | -2.6% | 7% | 0% | 49 / 94 | 17.2 | 29 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +23.0% | -42.6% | 2026-11-23 | 1.03 | 1254 | 36% | +7.3% | -2.6% | 7% | 0% | 49 / 94 | 17.2 | 29 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -37.5% | 2026-12-16 | 1.05 | 1103 | 38% | +7.9% | -2.3% | 7% | 0% | 67 / 102 | 16.5 | 29 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.9% | -35.8% | 2026-11-20 | 1.14 | 717 | 44% | +13.3% | -2.2% | 12% | 1% | 100 / 146 | 15.5 | 29 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.5% | -32.6% | 2026-11-20 | 1.16 | 717 | 44% | +13.3% | -2.2% | 12% | 1% | 100 / 146 | 15.5 | 29 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.7% | -29.3% | 2025-04-07 | 1.11 | 648 | 44% | +11.5% | -2.3% | 11% | 0% | 100 / 145 | 14.1 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.1% | -33.8% | 2026-11-20 | 1.14 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.8% | -30.9% | 2026-11-20 | 1.17 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +25.9% | -30.3% | 2026-11-20 | 1.13 | 578 | 49% | +17.4% | -0.7% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.2% | -28.1% | 2025-04-07 | 1.11 | 545 | 48% | +14.4% | -1.3% | 12% | 0% | 121 / 170 | 13.8 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +26.5% | -27.8% | 2025-04-07 | 1.21 | 708 | 48% | +16.2% | -1.4% | 14% | 1% | 129 / 181 | 18.9 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +26.1% | -27.8% | 2025-04-07 | 1.20 | 724 | 48% | +16.3% | -1.1% | 13% | 1% | 129 / 181 | 19.3 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +23.6% | -31.0% | 2026-11-20 | 1.09 | 573 | 51% | +29.0% | +0.9% | 17% | 3% | 202 / 327 | 27.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +25.0% | -29.9% | 2023-05-02 | 1.11 | 542 | 50% | +24.5% | +0.0% | 17% | 3% | 165 / 282 | 22.5 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +25.2% | -32.8% | 2026-11-20 | 1.09 | 566 | 50% | +20.9% | +0.0% | 15% | 2% | 148 / 219 | 18.3 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +26.1% | -31.6% | 2026-11-20 | 1.14 | 571 | 50% | +21.1% | -0.1% | 16% | 3% | 141 / 213 | 17.9 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +25.9% | -32.0% | 2026-11-20 | 1.13 | 608 | 49% | +20.0% | -0.7% | 14% | 2% | 140 / 206 | 18.5 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.5% | -28.2% | 2026-11-20 | 1.14 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.8% | -32.1% | 2019-10-08 | 1.02 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.0% | -32.3% | 2009-07-08 | 1.07 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +25.5% | -51.6% | 2009-07-08 | 1.00 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +22.0% | -35.4% | 2026-11-20 | 1.06 | 600 | 50% | +11.2% | +0.2% | 10% | 1% | 94 / 149 | 13.2 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +25.1% | -28.1% | 2026-11-20 | 1.13 | 590 | 49% | +14.0% | -0.7% | 13% | 2% | 113 / 170 | 14.8 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +24.3% | -30.6% | 2026-11-20 | 1.07 | 497 | 45% | +14.2% | -2.3% | 12% | 1% | 110 / 166 | 12.2 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +25.4% | -27.5% | 2026-11-20 | 1.14 | 554 | 49% | +16.1% | -0.7% | 13% | 1% | 128 / 181 | 14.8 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +27.3% | -27.6% | 2025-04-07 | 1.20 | 526 | 49% | +17.6% | -0.5% | 14% | 1% | 128 / 183 | 14.2 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +26.6% | -28.7% | 2021-05-13 | 1.17 | 482 | 49% | +17.6% | -0.7% | 14% | 1% | 128 / 183 | 13.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +27.0% | -30.1% | 2026-11-25 | 1.18 | 464 | 50% | +18.3% | +0.2% | 14% | 1% | 129 / 183 | 12.5 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +29.9% | -29.1% | 2026-11-20 | 1.29 | 803 | 49% | +18.6% | -0.6% | 14% | 1% | 118 / 166 | 19.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +29.3% | -29.5% | 2025-04-07 | 1.26 | 803 | 49% | +18.4% | -0.4% | 14% | 1% | 118 / 166 | 19.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; leash-wait 2 sessions | monthly EW | storm | +30.7% | -29.4% | 2026-11-20 | 1.31 | 794 | 49% | +20.4% | -0.7% | 15% | 1% | 120 / 170 | 19.9 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; leash-wait 2 sessions | monthly EW | storm [executed one close later] | +29.9% | -29.5% | 2025-04-07 | 1.28 | 794 | 49% | +20.4% | -0.2% | 14% | 1% | 120 / 170 | 19.9 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells only once the basket is 15% down | monthly EW | storm | +30.2% | -29.9% | 2026-11-20 | 1.29 | 763 | 51% | +21.6% | +0.3% | 15% | 1% | 132 / 181 | 20.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells only once the basket is 15% down | monthly EW | storm [executed one close later] | +29.5% | -29.6% | 2026-11-20 | 1.26 | 763 | 51% | +21.4% | +0.7% | 15% | 1% | 132 / 181 | 20.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm | +29.9% | -29.8% | 2026-11-20 | 1.28 | 774 | 50% | +21.1% | +0.0% | 15% | 1% | 129 / 180 | 20.5 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm [executed one close later] | +29.2% | -29.5% | 2025-04-07 | 1.25 | 774 | 50% | +20.9% | -0.1% | 15% | 1% | 129 / 180 | 20.5 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +20.0% | -29.0% | 2011-10-03 | 1.02 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +22.7% | -29.0% | 2026-11-20 | 1.09 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +19.7% | -29.0% | 2011-10-03 | 0.98 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +22.7% | -27.5% | 2011-12-19 | 1.13 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +35.3% | -30.9% | 2026-11-20 | 1.27 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +29.6% | -30.9% | 2026-11-20 | 1.19 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +29.1% | -30.9% | 2026-11-20 | 1.20 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +25.7% | -30.9% | 2026-11-20 | 1.14 | 651 | 48% | +16.4% | -0.9% | 13% | 2% | 119 / 171 | 16.2 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +26.6% | -30.9% | 2026-11-20 | 1.16 | 651 | 48% | +16.4% | -0.9% | 13% | 2% | 119 / 171 | 16.2 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +29.1% | -33.8% | 2020-04-03 | 1.20 | 651 | 48% | +16.4% | -0.9% | 13% | 2% | 119 / 171 | 16.2 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +27.3% | -31.8% | 2020-04-03 | 1.17 | 651 | 48% | +16.4% | -0.9% | 13% | 2% | 119 / 171 | 16.2 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +29.9% | -35.0% | 2020-04-03 | 1.21 | 651 | 48% | +16.4% | -0.9% | 13% | 2% | 119 / 171 | 16.2 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +29.9% | -34.7% | 2020-04-03 | 1.22 | 651 | 48% | +16.4% | -0.9% | 13% | 2% | 119 / 171 | 16.2 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +26.9% | -30.9% | 2026-11-20 | 1.16 | 658 | 49% | +16.4% | -0.3% | 13% | 2% | 111 / 164 | 15.8 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +29.5% | -33.9% | 2020-04-03 | 1.22 | 658 | 49% | +16.4% | -0.3% | 13% | 2% | 111 / 164 | 15.8 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +30.0% | -35.1% | 2020-04-03 | 1.22 | 658 | 49% | +16.4% | -0.3% | 13% | 2% | 111 / 164 | 15.8 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +30.3% | -34.8% | 2020-04-03 | 1.23 | 658 | 49% | +16.4% | -0.3% | 13% | 2% | 111 / 164 | 15.8 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +28.3% | -30.9% | 2026-11-20 | 1.17 | 599 | 47% | +16.8% | -1.3% | 14% | 2% | 129 / 182 | 15.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +33.6% | -30.9% | 2026-11-20 | 1.28 | 599 | 47% | +16.8% | -1.3% | 14% | 2% | 129 / 182 | 15.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +32.0% | -30.9% | 2026-11-20 | 1.27 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +29.9% | -30.9% | 2026-11-20 | 1.16 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +33.1% | -30.9% | 2026-11-20 | 1.20 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +26.0% | -30.9% | 2026-11-20 | 1.12 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +29.2% | -30.9% | 2026-11-20 | 1.13 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +31.1% | -30.9% | 2026-11-20 | 1.17 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +30.3% | -30.9% | 2026-11-20 | 1.19 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +35.7% | -30.9% | 2026-11-20 | 1.29 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +39.0% | -30.9% | 2026-11-20 | 1.32 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +31.3% | -30.9% | 2026-11-20 | 1.23 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +35.0% | -30.9% | 2026-11-20 | 1.25 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +37.0% | -30.9% | 2026-11-20 | 1.29 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +29.2% | -30.9% | 2026-11-20 | 1.17 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +33.1% | -30.9% | 2026-11-20 | 1.24 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +34.9% | -30.9% | 2026-11-20 | 1.27 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +36.2% | -30.9% | 2026-11-20 | 1.29 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm, 2x in V windows | +35.2% | -29.1% | 2026-11-20 | 1.39 | 803 | 49% | +18.6% | -0.6% | 14% | 1% | 118 / 166 | 19.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +39.9% | -29.1% | 2026-11-20 | 1.38 | 803 | 49% | +18.6% | -0.6% | 14% | 1% | 118 / 166 | 19.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed [executed one close later] | +38.3% | -32.2% | 2009-07-08 | 1.34 | 803 | 49% | +18.4% | -0.4% | 14% | 1% | 118 / 166 | 19.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm, 2x in V windows | +35.4% | -29.5% | 2026-11-20 | 1.39 | 789 | 51% | +20.9% | +0.3% | 14% | 1% | 129 / 175 | 20.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +40.1% | -30.4% | 2010-07-02 | 1.38 | 789 | 51% | +20.9% | +0.3% | 14% | 1% | 129 / 175 | 20.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm, 2x in V windows | +35.3% | -33.3% | 2026-11-20 | 1.37 | 757 | 50% | +21.2% | +0.2% | 15% | 1% | 137 / 186 | 20.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +40.0% | -33.3% | 2026-11-20 | 1.37 | 757 | 50% | +21.2% | +0.2% | 15% | 1% | 137 / 186 | 20.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm, 2x in V windows | +34.2% | -34.8% | 2026-11-20 | 1.34 | 794 | 49% | +20.5% | -0.4% | 15% | 1% | 132 / 182 | 21.3 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +38.8% | -34.8% | 2026-11-20 | 1.34 | 794 | 49% | +20.5% | -0.4% | 15% | 1% | 132 / 182 | 21.3 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +33.4% | -29.1% | 2026-11-20 | 1.30 | 803 | 49% | +18.6% | -0.6% | 14% | 1% | 118 / 166 | 19.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book [executed one close later] | +32.6% | -29.5% | 2025-04-07 | 1.27 | 803 | 49% | +18.4% | -0.4% | 14% | 1% | 118 / 166 | 19.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +37.1% | -29.1% | 2026-11-20 | 1.36 | 803 | 49% | +18.6% | -0.6% | 14% | 1% | 118 / 166 | 19.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book [executed one close later] | +35.6% | -29.5% | 2010-07-02 | 1.31 | 803 | 49% | +18.4% | -0.4% | 14% | 1% | 118 / 166 | 19.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +38.7% | -29.1% | 2026-11-20 | 1.38 | 803 | 49% | +18.6% | -0.6% | 14% | 1% | 118 / 166 | 19.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book [executed one close later] | +37.2% | -29.5% | 2010-07-02 | 1.34 | 803 | 49% | +18.4% | -0.4% | 14% | 1% | 118 / 166 | 19.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.7% | -29.1% | 2026-11-20 | 1.40 | 803 | 49% | +18.6% | -0.6% | 14% | 1% | 118 / 166 | 19.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +38.3% | -29.5% | 2010-07-02 | 1.36 | 803 | 49% | +18.4% | -0.4% | 14% | 1% | 118 / 166 | 19.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; leash-wait 2 sessions | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +40.7% | -29.4% | 2026-11-20 | 1.42 | 794 | 49% | +20.4% | -0.7% | 15% | 1% | 120 / 170 | 19.9 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells only once the basket is 15% down | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.8% | -30.4% | 2010-07-02 | 1.40 | 763 | 51% | +21.6% | +0.3% | 15% | 1% | 132 / 181 | 20.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.6% | -29.8% | 2026-11-20 | 1.40 | 774 | 50% | +21.1% | +0.0% | 15% | 1% | 129 / 180 | 20.5 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +26.9% | -35.3% | 2026-11-20 | 1.14 | 681 | 48% | +16.4% | -0.9% | 13% | 2% | 131 / 181 | 18.2 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.4% | -32.3% | 2026-11-20 | 1.16 | 681 | 48% | +16.4% | -0.9% | 13% | 2% | 131 / 181 | 18.2 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.7% | -31.2% | 2026-11-23 | 1.15 | 691 | 47% | +14.3% | -1.2% | 12% | 1% | 122 / 167 | 17.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +25.0% | -46.2% | 2009-07-08 | 1.00 | 681 | 48% | +16.4% | -0.9% | 13% | 2% | 131 / 181 | 18.2 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +35.7% | -32.3% | 2026-11-20 | 1.27 | 681 | 48% | +16.4% | -0.9% | 13% | 2% | 131 / 181 | 18.2 | 29 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.5% | -37.1% | 2026-11-23 | 1.05 | 564 | 46% | +13.8% | -1.6% | 11% | 1% | 118 / 163 | 13.6 | 29 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.1% | -33.3% | 2026-11-23 | 1.06 | 564 | 46% | +13.8% | -1.6% | 11% | 1% | 118 / 163 | 13.6 | 29 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.3% | -32.9% | 2026-12-21 | 1.06 | 531 | 47% | +13.6% | -0.9% | 11% | 1% | 118 / 162 | 12.7 | 29 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +27.9% | -30.5% | 2026-11-20 | 1.17 | 610 | 49% | +19.1% | -0.5% | 14% | 2% | 152 / 198 | 17.9 | 29 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +26.9% | -28.7% | 2025-04-07 | 1.17 | 610 | 49% | +19.1% | -0.5% | 14% | 2% | 152 / 198 | 17.9 | 29 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.3% | -29.0% | 2025-04-07 | 1.16 | 622 | 48% | +17.0% | -0.6% | 14% | 1% | 123 / 182 | 16.8 | 29 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.4% | -28.5% | 2018-12-24 | 1.13 | 610 | 49% | +19.1% | -0.5% | 14% | 2% | 152 / 198 | 17.9 | 29 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.7% | -33.4% | 2019-10-02 | 1.01 | 610 | 49% | +19.1% | -0.5% | 14% | 2% | 152 / 198 | 17.9 | 29 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +22.9% | -29.6% | 2018-12-24 | 1.07 | 610 | 49% | +19.1% | -0.5% | 14% | 2% | 152 / 198 | 17.9 | 29 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +25.4% | -51.8% | 2008-10-27 | 1.00 | 610 | 49% | +19.1% | -0.5% | 14% | 2% | 152 / 198 | 17.9 | 29 |
| Ab10.Q75.An30 | daily | Caution/Exit | drift | storm | +24.6% | -45.8% | 2026-11-23 | 1.04 | 1083 | 35% | +7.1% | -2.7% | 7% | 0% | 49 / 91 | 14.5 | 26 |
| Ab10.Q75.An30 | daily | Caution/Exit | monthly EW | storm | +23.8% | -44.5% | 2026-11-23 | 1.03 | 1083 | 35% | +7.1% | -2.7% | 7% | 0% | 49 / 91 | 14.5 | 26 |
| Ab10.Q75.An30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.5% | -39.7% | 2026-12-16 | 1.06 | 947 | 37% | +7.7% | -2.3% | 7% | 0% | 68 / 99 | 13.9 | 26 |
| Ab10.Q75.An30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.4% | -35.5% | 2026-11-20 | 1.11 | 629 | 43% | +12.1% | -2.5% | 11% | 0% | 98 / 139 | 12.9 | 26 |
| Ab10.Q75.An30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.8% | -32.3% | 2026-11-20 | 1.11 | 629 | 43% | +12.1% | -2.5% | 11% | 0% | 98 / 139 | 12.9 | 26 |
| Ab10.Q75.An30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.1% | -29.4% | 2023-05-02 | 1.06 | 562 | 43% | +9.9% | -2.8% | 10% | 0% | 99 / 138 | 11.6 | 26 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +25.8% | -33.4% | 2026-11-20 | 1.07 | 512 | 46% | +14.8% | -1.9% | 12% | 2% | 119 / 169 | 12.7 | 26 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +25.2% | -30.6% | 2026-11-20 | 1.08 | 512 | 46% | +14.8% | -1.9% | 12% | 2% | 119 / 169 | 12.7 | 26 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +24.3% | -33.9% | 2009-07-08 | 1.04 | 512 | 46% | +14.9% | -2.0% | 12% | 2% | 119 / 169 | 12.7 | 26 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -27.9% | 2026-11-23 | 1.03 | 479 | 45% | +11.7% | -2.6% | 10% | 0% | 115 / 158 | 11.2 | 26 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.1% | -28.0% | 2026-11-20 | 1.05 | 512 | 46% | +14.8% | -1.9% | 12% | 2% | 119 / 169 | 12.7 | 26 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +18.6% | -33.2% | 2019-10-08 | 0.94 | 512 | 46% | +14.8% | -1.9% | 12% | 2% | 119 / 169 | 12.7 | 26 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.3% | -38.5% | 2009-07-08 | 0.98 | 512 | 46% | +14.8% | -1.9% | 12% | 2% | 119 / 169 | 12.7 | 26 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +23.3% | -56.3% | 2009-07-08 | 0.92 | 512 | 46% | +14.8% | -1.9% | 12% | 2% | 119 / 169 | 12.7 | 26 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +28.3% | -29.1% | 2011-10-03 | 1.21 | 734 | 48% | +17.5% | -1.1% | 13% | 1% | 112 / 159 | 17.2 | 26 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +27.7% | -33.9% | 2009-07-08 | 1.17 | 734 | 48% | +17.2% | -0.7% | 13% | 1% | 112 / 159 | 17.2 | 26 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +36.4% | -32.4% | 2010-07-02 | 1.29 | 734 | 48% | +17.5% | -1.1% | 13% | 1% | 112 / 159 | 17.2 | 26 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +35.0% | -33.9% | 2009-07-08 | 1.24 | 734 | 48% | +17.2% | -0.7% | 13% | 1% | 112 / 159 | 17.2 | 26 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm | +28.5% | -30.1% | 2026-11-20 | 1.21 | 705 | 49% | +20.2% | -0.6% | 14% | 1% | 126 / 173 | 18.0 | 26 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm [executed one close later] | +27.9% | -33.9% | 2009-07-08 | 1.18 | 705 | 49% | +20.0% | -0.3% | 14% | 1% | 126 / 173 | 18.0 | 26 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +36.5% | -33.3% | 2010-07-02 | 1.29 | 705 | 49% | +20.2% | -0.6% | 14% | 1% | 126 / 173 | 18.0 | 26 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; leash-wait 2 sessions | monthly EW | storm | +29.1% | -30.0% | 2026-11-20 | 1.22 | 724 | 48% | +19.5% | -1.1% | 14% | 1% | 117 / 164 | 17.5 | 26 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; leash-wait 2 sessions | monthly EW | storm [executed one close later] | +28.2% | -33.9% | 2009-07-08 | 1.19 | 724 | 49% | +19.4% | -0.5% | 14% | 1% | 117 / 164 | 17.5 | 26 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; leash-wait 2 sessions | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +37.2% | -31.6% | 2010-07-02 | 1.31 | 724 | 48% | +19.5% | -1.1% | 14% | 1% | 117 / 164 | 17.5 | 26 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells only once the basket is 15% down | monthly EW | storm | +28.5% | -30.5% | 2026-11-20 | 1.20 | 694 | 50% | +20.6% | -0.2% | 14% | 1% | 128 / 175 | 17.9 | 26 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells only once the basket is 15% down | monthly EW | storm [executed one close later] | +28.0% | -33.9% | 2009-07-08 | 1.17 | 694 | 50% | +20.4% | -0.1% | 14% | 1% | 128 / 175 | 17.9 | 26 |
| Ab10.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells only once the basket is 15% down | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +36.4% | -35.2% | 2010-07-02 | 1.28 | 694 | 50% | +20.6% | -0.2% | 14% | 1% | 128 / 175 | 17.9 | 26 |
| Ab10.Q75.An30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +26.2% | -33.9% | 2026-11-20 | 1.09 | 607 | 45% | +14.0% | -2.6% | 12% | 2% | 125 / 170 | 15.2 | 26 |
| Ab10.Q75.An30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +25.6% | -31.2% | 2026-11-20 | 1.10 | 607 | 45% | +14.0% | -2.6% | 12% | 2% | 125 / 170 | 15.2 | 26 |
| Ab10.Q75.An30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +24.9% | -30.2% | 2026-11-23 | 1.09 | 613 | 45% | +12.1% | -2.6% | 10% | 1% | 116 / 158 | 14.2 | 26 |
| Ab10.Q75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.5% | -36.6% | 2026-11-23 | 1.00 | 485 | 45% | +12.6% | -2.4% | 11% | 1% | 118 / 158 | 11.3 | 26 |
| Ab10.Q75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.2% | -32.6% | 2026-11-23 | 1.01 | 485 | 45% | +12.6% | -2.4% | 11% | 1% | 118 / 158 | 11.3 | 26 |
| Ab10.Q75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.6% | -34.5% | 2011-11-25 | 0.97 | 454 | 48% | +12.3% | -2.1% | 10% | 1% | 118 / 157 | 10.6 | 26 |
| Ab10.Q75.An30 | month-end | Caution/Exit | drift | storm | +28.8% | -29.4% | 2025-04-07 | 1.17 | 526 | 49% | +18.0% | -0.4% | 14% | 2% | 151 / 193 | 15.2 | 26 |
| Ab10.Q75.An30 | month-end | Caution/Exit | monthly EW | storm | +27.8% | -28.2% | 2025-04-07 | 1.17 | 526 | 49% | +18.0% | -0.4% | 14% | 2% | 151 / 193 | 15.2 | 26 |
| Ab10.Q75.An30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.9% | -28.5% | 2025-04-07 | 1.16 | 540 | 48% | +16.0% | -0.6% | 13% | 1% | 123 / 177 | 14.3 | 26 |
| Ab10.Q75.An30 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.5% | -28.9% | 2018-12-24 | 1.15 | 526 | 49% | +18.0% | -0.4% | 14% | 2% | 151 / 193 | 15.2 | 26 |
| Ab10.Q75.An30 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.9% | -33.0% | 2019-10-02 | 1.04 | 526 | 49% | +18.0% | -0.4% | 14% | 2% | 151 / 193 | 15.2 | 26 |
| Ab10.Q75.An30 | month-end | Caution/Exit | monthly EW | trend half | +23.7% | -30.0% | 2018-12-24 | 1.08 | 526 | 49% | +18.0% | -0.4% | 14% | 2% | 151 / 193 | 15.2 | 26 |
| Ab10.Q75.An30 | month-end | Caution/Exit | monthly EW | none | +25.9% | -50.6% | 2008-10-27 | 1.00 | 526 | 49% | +18.0% | -0.4% | 14% | 2% | 151 / 193 | 15.2 | 26 |
| Ab8.Q75.An30 | daily | Caution/Exit | drift | storm | +25.6% | -46.0% | 2026-11-23 | 1.06 | 959 | 35% | +7.0% | -3.2% | 7% | 0% | 49 / 90 | 12.6 | 22 |
| Ab8.Q75.An30 | daily | Caution/Exit | monthly EW | storm | +24.9% | -44.7% | 2026-11-23 | 1.06 | 959 | 35% | +7.0% | -3.2% | 7% | 0% | 49 / 90 | 12.6 | 22 |
| Ab8.Q75.An30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.3% | -39.9% | 2026-12-16 | 1.07 | 822 | 37% | +7.8% | -2.6% | 7% | 0% | 70 / 99 | 12.0 | 22 |
| Ab8.Q75.An30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.9% | -35.5% | 2026-11-20 | 1.13 | 550 | 43% | +12.3% | -2.9% | 12% | 1% | 97 / 136 | 11.0 | 22 |
| Ab8.Q75.An30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.1% | -32.3% | 2026-11-20 | 1.14 | 550 | 43% | +12.3% | -2.9% | 12% | 1% | 97 / 136 | 11.0 | 22 |
| Ab8.Q75.An30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.1% | -33.0% | 2009-07-10 | 1.03 | 481 | 42% | +10.0% | -3.5% | 11% | 0% | 99 / 136 | 9.8 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.3% | -33.3% | 2026-11-20 | 1.11 | 450 | 47% | +15.2% | -1.7% | 13% | 2% | 126 / 166 | 11.0 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.8% | -30.3% | 2026-11-20 | 1.12 | 450 | 47% | +15.2% | -1.7% | 13% | 2% | 126 / 166 | 11.0 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +25.8% | -34.8% | 2009-07-10 | 1.08 | 450 | 47% | +15.3% | -1.9% | 13% | 2% | 126 / 166 | 11.0 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.5% | -34.2% | 2026-11-23 | 1.04 | 415 | 44% | +11.7% | -2.9% | 11% | 0% | 118 / 154 | 9.5 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.4% | -28.0% | 2023-02-21 | 1.09 | 450 | 47% | +15.2% | -1.7% | 13% | 2% | 126 / 166 | 11.0 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.7% | -33.8% | 2019-10-08 | 0.98 | 450 | 47% | +15.2% | -1.7% | 13% | 2% | 126 / 166 | 11.0 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.7% | -40.6% | 2009-07-14 | 1.03 | 450 | 47% | +15.2% | -1.7% | 13% | 2% | 126 / 166 | 11.0 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +25.0% | -58.3% | 2009-07-10 | 0.97 | 450 | 47% | +15.2% | -1.7% | 13% | 2% | 126 / 166 | 11.0 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +29.6% | -28.2% | 2026-11-20 | 1.24 | 669 | 49% | +18.2% | -0.7% | 14% | 1% | 112 / 157 | 15.5 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +29.2% | -34.8% | 2009-07-10 | 1.22 | 669 | 49% | +17.9% | -0.4% | 14% | 1% | 112 / 157 | 15.5 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +37.6% | -28.4% | 2023-10-26 | 1.33 | 669 | 49% | +18.2% | -0.7% | 14% | 1% | 112 / 157 | 15.5 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +36.9% | -34.8% | 2009-07-10 | 1.30 | 669 | 49% | +17.9% | -0.4% | 14% | 1% | 112 / 157 | 15.5 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm | +29.3% | -30.0% | 2026-11-20 | 1.23 | 641 | 50% | +21.1% | +0.1% | 15% | 1% | 128 / 171 | 16.2 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm [executed one close later] | +28.8% | -34.8% | 2009-07-10 | 1.20 | 641 | 50% | +20.9% | +0.1% | 15% | 1% | 128 / 171 | 16.2 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +37.1% | -31.0% | 2010-07-02 | 1.30 | 641 | 50% | +21.1% | +0.1% | 15% | 1% | 128 / 171 | 16.2 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; leash-wait 2 sessions | monthly EW | storm | +30.3% | -29.4% | 2026-11-20 | 1.26 | 659 | 49% | +20.3% | -0.8% | 15% | 1% | 119 / 162 | 15.8 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; leash-wait 2 sessions | monthly EW | storm [executed one close later] | +29.5% | -34.8% | 2009-07-10 | 1.22 | 659 | 50% | +20.2% | -0.1% | 15% | 1% | 119 / 162 | 15.8 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; leash-wait 2 sessions | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +38.2% | -29.4% | 2026-11-20 | 1.34 | 659 | 49% | +20.3% | -0.8% | 15% | 1% | 119 / 162 | 15.8 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells only once the basket is 15% down | monthly EW | storm | +29.4% | -29.8% | 2026-11-20 | 1.22 | 631 | 50% | +21.5% | +0.2% | 15% | 1% | 132 / 173 | 16.2 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells only once the basket is 15% down | monthly EW | storm [executed one close later] | +28.9% | -34.8% | 2009-07-10 | 1.19 | 631 | 51% | +21.2% | +0.6% | 15% | 1% | 132 / 173 | 16.2 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells only once the basket is 15% down | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +37.3% | -34.3% | 2010-07-02 | 1.29 | 631 | 50% | +21.5% | +0.2% | 15% | 1% | 132 / 173 | 16.2 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.3% | -34.1% | 2026-11-20 | 1.11 | 537 | 45% | +14.4% | -2.6% | 13% | 3% | 127 / 168 | 13.3 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.6% | -31.2% | 2026-11-20 | 1.12 | 537 | 45% | +14.4% | -2.6% | 13% | 3% | 127 / 168 | 13.3 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.4% | -30.2% | 2026-11-23 | 1.09 | 540 | 44% | +12.1% | -2.8% | 11% | 1% | 118 / 154 | 12.3 | 22 |
| Ab8.Q75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.5% | -37.0% | 2026-11-23 | 1.02 | 431 | 44% | +12.6% | -3.2% | 11% | 1% | 113 / 153 | 9.8 | 22 |
| Ab8.Q75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.0% | -33.3% | 2026-11-23 | 1.03 | 431 | 44% | +12.6% | -3.2% | 11% | 1% | 113 / 153 | 9.8 | 22 |
| Ab8.Q75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.4% | -32.8% | 2026-12-21 | 1.03 | 398 | 47% | +12.4% | -2.6% | 11% | 1% | 116 / 153 | 9.2 | 22 |
| Ab8.Q75.An30 | month-end | Caution/Exit | drift | storm | +30.2% | -29.9% | 2025-04-07 | 1.19 | 459 | 49% | +18.8% | -0.5% | 14% | 2% | 152 / 192 | 13.2 | 22 |
| Ab8.Q75.An30 | month-end | Caution/Exit | monthly EW | storm | +28.9% | -28.1% | 2025-04-07 | 1.19 | 459 | 49% | +18.8% | -0.5% | 14% | 2% | 152 / 192 | 13.2 | 22 |
| Ab8.Q75.An30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +28.8% | -28.9% | 2023-05-02 | 1.18 | 471 | 47% | +16.4% | -1.2% | 13% | 1% | 123 / 173 | 12.2 | 22 |
| Ab8.Q75.An30 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.5% | -28.6% | 2018-12-24 | 1.17 | 459 | 49% | +18.8% | -0.5% | 14% | 2% | 152 / 192 | 13.2 | 22 |
| Ab8.Q75.An30 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.8% | -31.9% | 2019-03-06 | 1.06 | 459 | 49% | +18.8% | -0.5% | 14% | 2% | 152 / 192 | 13.2 | 22 |
| Ab8.Q75.An30 | month-end | Caution/Exit | monthly EW | trend half | +24.8% | -29.7% | 2018-12-24 | 1.10 | 459 | 49% | +18.8% | -0.5% | 14% | 2% | 152 / 192 | 13.2 | 22 |
| Ab8.Q75.An30 | month-end | Caution/Exit | monthly EW | none | +27.0% | -50.8% | 2008-10-27 | 1.03 | 459 | 49% | +18.8% | -0.5% | 14% | 2% | 152 / 192 | 13.2 | 22 |
| G15.U75.G67 | daily | Caution/Exit | drift | storm | +24.9% | -39.0% | 2026-11-25 | 1.08 | 1132 | 37% | +7.8% | -2.6% | 7% | 0% | 50 / 96 | 15.9 | 25 |
| G15.U75.G67 | daily | Caution/Exit | monthly EW | storm | +24.2% | -38.1% | 2026-11-25 | 1.08 | 1132 | 37% | +7.8% | -2.6% | 7% | 0% | 50 / 96 | 15.9 | 25 |
| G15.U75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -31.7% | 2026-11-23 | 1.06 | 992 | 39% | +8.2% | -2.3% | 7% | 0% | 69 / 104 | 15.2 | 25 |
| G15.U75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.3% | -33.6% | 2026-11-20 | 1.18 | 649 | 44% | +13.6% | -2.1% | 12% | 0% | 102 / 149 | 14.3 | 25 |
| G15.U75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +28.3% | -30.3% | 2026-11-20 | 1.22 | 649 | 44% | +13.6% | -2.1% | 12% | 0% | 102 / 149 | 14.3 | 25 |
| G15.U75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.2% | -30.2% | 2025-04-07 | 1.15 | 583 | 44% | +12.4% | -2.1% | 12% | 0% | 102 / 149 | 13.0 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.4% | -31.7% | 2026-11-20 | 1.17 | 538 | 50% | +17.0% | -0.3% | 13% | 1% | 130 / 181 | 14.5 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.2% | -28.2% | 2026-11-20 | 1.21 | 538 | 50% | +17.0% | -0.3% | 13% | 1% | 130 / 181 | 14.5 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +27.8% | -29.5% | 2025-04-07 | 1.19 | 538 | 50% | +17.1% | -0.1% | 13% | 1% | 130 / 181 | 14.5 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +26.6% | -29.4% | 2025-04-07 | 1.16 | 506 | 48% | +14.3% | -1.2% | 12% | 0% | 121 / 171 | 13.0 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.4% | -26.4% | 2018-12-24 | 1.17 | 538 | 50% | +17.0% | -0.3% | 13% | 1% | 130 / 181 | 14.5 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.4% | -36.2% | 2019-10-22 | 1.04 | 538 | 50% | +17.0% | -0.3% | 13% | 1% | 130 / 181 | 14.5 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.3% | -33.4% | 2009-07-07 | 1.09 | 538 | 50% | +17.0% | -0.3% | 13% | 1% | 130 / 181 | 14.5 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +25.7% | -54.3% | 2008-10-09 | 1.02 | 538 | 50% | +17.0% | -0.3% | 13% | 1% | 130 / 181 | 14.5 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +31.6% | -29.7% | 2026-11-20 | 1.34 | 760 | 50% | +18.8% | -0.3% | 14% | 1% | 117 / 165 | 18.7 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +31.6% | -29.8% | 2025-04-07 | 1.33 | 760 | 49% | +18.3% | -0.3% | 14% | 1% | 117 / 165 | 18.7 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +41.9% | -30.7% | 2023-10-27 | 1.44 | 760 | 50% | +18.8% | -0.3% | 14% | 1% | 117 / 165 | 18.7 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +40.4% | -31.8% | 2023-10-27 | 1.40 | 760 | 49% | +18.3% | -0.3% | 14% | 1% | 117 / 165 | 18.7 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm | +31.4% | -30.2% | 2026-11-20 | 1.33 | 730 | 50% | +21.1% | +0.2% | 15% | 1% | 128 / 178 | 19.4 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm [executed one close later] | +31.3% | -29.8% | 2025-04-07 | 1.32 | 730 | 50% | +20.8% | +0.3% | 14% | 1% | 128 / 178 | 19.4 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +41.4% | -30.7% | 2023-10-27 | 1.43 | 730 | 50% | +21.1% | +0.2% | 15% | 1% | 128 / 178 | 19.4 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; leash-wait 2 sessions | monthly EW | storm | +32.1% | -30.1% | 2026-11-20 | 1.35 | 750 | 50% | +20.4% | -0.4% | 15% | 1% | 119 / 169 | 18.9 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; leash-wait 2 sessions | monthly EW | storm [executed one close later] | +31.9% | -29.8% | 2026-11-20 | 1.33 | 750 | 50% | +20.3% | -0.0% | 14% | 1% | 119 / 169 | 18.9 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; leash-wait 2 sessions | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +42.5% | -30.7% | 2023-10-27 | 1.45 | 750 | 50% | +20.4% | -0.4% | 15% | 1% | 119 / 169 | 18.9 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells only once the basket is 15% down | monthly EW | storm | +31.6% | -30.6% | 2026-11-20 | 1.33 | 718 | 51% | +21.5% | +0.4% | 15% | 1% | 131 / 180 | 19.3 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells only once the basket is 15% down | monthly EW | storm [executed one close later] | +31.6% | -30.4% | 2026-11-20 | 1.32 | 718 | 51% | +21.2% | +1.2% | 14% | 1% | 131 / 180 | 19.3 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells only once the basket is 15% down | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +41.6% | -31.1% | 2010-07-02 | 1.43 | 718 | 51% | +21.5% | +0.4% | 15% | 1% | 131 / 180 | 19.3 | 25 |
| G15.U75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.9% | -30.5% | 2025-04-07 | 1.18 | 627 | 49% | +16.6% | -0.8% | 13% | 1% | 135 / 184 | 17.2 | 25 |
| G15.U75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.3% | -28.8% | 2025-04-07 | 1.20 | 627 | 49% | +16.6% | -0.8% | 13% | 1% | 135 / 184 | 17.2 | 25 |
| G15.U75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.3% | -30.8% | 2025-04-07 | 1.15 | 634 | 48% | +14.2% | -1.0% | 12% | 0% | 123 / 171 | 16.1 | 25 |
| G15.U75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.8% | -32.3% | 2026-11-23 | 1.06 | 519 | 47% | +13.6% | -1.5% | 11% | 1% | 118 / 166 | 12.6 | 25 |
| G15.U75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.2% | -30.2% | 2020-04-09 | 1.07 | 519 | 47% | +13.6% | -1.5% | 11% | 1% | 118 / 166 | 12.6 | 25 |
| G15.U75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.1% | -32.7% | 2019-01-14 | 1.07 | 488 | 48% | +13.0% | -0.8% | 11% | 0% | 118 / 164 | 11.8 | 25 |
| G15.U75.G67 | month-end | Caution/Exit | drift | storm | +28.1% | -29.7% | 2025-04-07 | 1.16 | 560 | 49% | +19.2% | -0.5% | 15% | 1% | 152 / 202 | 16.7 | 25 |
| G15.U75.G67 | month-end | Caution/Exit | monthly EW | storm | +27.3% | -27.8% | 2025-04-07 | 1.17 | 560 | 49% | +19.2% | -0.5% | 15% | 1% | 152 / 202 | 16.7 | 25 |
| G15.U75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +26.5% | -29.5% | 2025-04-07 | 1.14 | 568 | 49% | +16.3% | -0.5% | 14% | 1% | 148 / 186 | 15.7 | 25 |
| G15.U75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.8% | -27.8% | 2018-12-24 | 1.14 | 560 | 49% | +19.2% | -0.5% | 15% | 1% | 152 / 202 | 16.7 | 25 |
| G15.U75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.1% | -32.8% | 2019-03-06 | 1.03 | 560 | 49% | +19.2% | -0.5% | 15% | 1% | 152 / 202 | 16.7 | 25 |
| G15.U75.G67 | month-end | Caution/Exit | monthly EW | trend half | +22.9% | -30.5% | 2008-10-27 | 1.06 | 560 | 49% | +19.2% | -0.5% | 15% | 1% | 152 / 202 | 16.7 | 25 |
| G15.U75.G67 | month-end | Caution/Exit | monthly EW | none | +25.0% | -53.5% | 2008-10-27 | 0.98 | 560 | 49% | +19.2% | -0.5% | 15% | 1% | 152 / 202 | 16.7 | 25 |
| Ab10.U75.An30 | daily | Caution/Exit | drift | storm | +24.4% | -43.2% | 2026-11-25 | 1.04 | 1006 | 35% | +6.5% | -2.8% | 6% | 0% | 50 / 91 | 13.4 | 23 |
| Ab10.U75.An30 | daily | Caution/Exit | monthly EW | storm | +23.7% | -42.1% | 2026-11-25 | 1.03 | 1006 | 35% | +6.5% | -2.8% | 6% | 0% | 50 / 91 | 13.4 | 23 |
| Ab10.U75.An30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.1% | -35.8% | 2026-11-23 | 1.06 | 871 | 38% | +6.9% | -2.5% | 6% | 0% | 70 / 99 | 12.8 | 23 |
| Ab10.U75.An30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.5% | -31.3% | 2026-11-20 | 1.10 | 578 | 43% | +10.4% | -2.7% | 10% | 0% | 99 / 137 | 11.7 | 23 |
| Ab10.U75.An30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.4% | -29.1% | 2011-10-03 | 1.12 | 578 | 43% | +10.4% | -2.7% | 10% | 0% | 99 / 137 | 11.7 | 23 |
| Ab10.U75.An30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.5% | -30.6% | 2025-04-07 | 1.07 | 508 | 42% | +9.1% | -3.2% | 9% | 0% | 99 / 137 | 10.4 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.3% | -30.3% | 2025-04-07 | 1.11 | 472 | 48% | +13.8% | -0.9% | 11% | 1% | 121 / 168 | 11.8 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.8% | -28.7% | 2025-04-07 | 1.13 | 472 | 48% | +13.8% | -0.9% | 11% | 1% | 121 / 168 | 11.8 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +26.4% | -30.1% | 2025-04-07 | 1.11 | 472 | 48% | +13.8% | -1.4% | 11% | 1% | 121 / 168 | 11.8 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.0% | -29.8% | 2025-04-07 | 1.07 | 438 | 45% | +10.6% | -2.5% | 10% | 0% | 112 / 156 | 10.2 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.1% | -26.3% | 2019-10-22 | 1.08 | 472 | 48% | +13.8% | -0.9% | 11% | 1% | 121 / 168 | 11.8 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.1% | -38.0% | 2019-10-22 | 0.95 | 472 | 48% | +13.8% | -0.9% | 11% | 1% | 121 / 168 | 11.8 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.6% | -36.4% | 2009-07-08 | 0.99 | 472 | 48% | +13.8% | -0.9% | 11% | 1% | 121 / 168 | 11.8 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +23.9% | -54.7% | 2009-07-08 | 0.94 | 472 | 48% | +13.8% | -0.9% | 11% | 1% | 121 / 168 | 11.8 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.2% | -28.9% | 2025-04-07 | 1.26 | 683 | 49% | +17.1% | -0.8% | 12% | 1% | 112 / 157 | 16.0 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.4% | -30.4% | 2025-04-07 | 1.26 | 683 | 48% | +16.6% | -0.7% | 13% | 1% | 112 / 157 | 16.0 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +38.9% | -30.0% | 2023-10-27 | 1.34 | 683 | 49% | +17.1% | -0.8% | 12% | 1% | 112 / 157 | 16.0 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +38.0% | -31.1% | 2023-10-27 | 1.32 | 683 | 48% | +16.6% | -0.7% | 13% | 1% | 112 / 157 | 16.0 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm | +30.2% | -28.9% | 2025-04-07 | 1.26 | 657 | 50% | +19.7% | -0.4% | 14% | 1% | 124 / 170 | 16.7 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm [executed one close later] | +30.3% | -30.4% | 2025-04-07 | 1.26 | 657 | 49% | +19.4% | -0.3% | 13% | 1% | 124 / 170 | 16.7 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +38.7% | -33.9% | 2010-07-02 | 1.33 | 657 | 50% | +19.7% | -0.4% | 14% | 1% | 124 / 170 | 16.7 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; leash-wait 2 sessions | monthly EW | storm | +30.9% | -28.9% | 2025-04-07 | 1.28 | 676 | 49% | +19.0% | -0.9% | 13% | 1% | 114 / 161 | 16.3 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; leash-wait 2 sessions | monthly EW | storm [executed one close later] | +30.8% | -30.4% | 2025-04-07 | 1.27 | 676 | 49% | +18.8% | -0.5% | 13% | 1% | 114 / 161 | 16.3 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; leash-wait 2 sessions | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.6% | -30.0% | 2023-10-27 | 1.36 | 676 | 49% | +19.0% | -0.9% | 13% | 1% | 114 / 161 | 16.3 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells only once the basket is 15% down | monthly EW | storm | +30.4% | -28.9% | 2025-04-07 | 1.26 | 648 | 50% | +20.1% | -0.2% | 14% | 1% | 126 / 172 | 16.6 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells only once the basket is 15% down | monthly EW | storm [executed one close later] | +30.4% | -30.4% | 2025-04-07 | 1.25 | 648 | 50% | +19.7% | -0.1% | 13% | 1% | 126 / 172 | 16.6 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells only once the basket is 15% down | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +38.8% | -36.5% | 2010-07-02 | 1.32 | 648 | 50% | +20.1% | -0.2% | 14% | 1% | 126 / 172 | 16.6 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +26.9% | -30.6% | 2025-04-07 | 1.11 | 557 | 48% | +13.2% | -1.7% | 11% | 1% | 131 / 172 | 14.3 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.2% | -28.9% | 2025-04-07 | 1.13 | 557 | 48% | +13.2% | -1.7% | 11% | 1% | 131 / 172 | 14.3 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +24.3% | -30.8% | 2025-04-07 | 1.09 | 564 | 46% | +10.9% | -2.0% | 10% | 0% | 119 / 158 | 13.3 | 23 |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +23.2% | -33.7% | 2011-12-19 | 0.95 | 453 | 46% | +10.1% | -2.3% | 9% | 1% | 118 / 154 | 10.3 | 23 |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +22.7% | -33.0% | 2011-12-19 | 0.96 | 453 | 46% | +10.1% | -2.3% | 9% | 1% | 118 / 154 | 10.3 | 23 |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +21.7% | -36.1% | 2011-12-19 | 0.91 | 422 | 47% | +9.7% | -2.4% | 9% | 0% | 117 / 152 | 9.6 | 23 |
| Ab10.U75.An30 | month-end | Caution/Exit | drift | storm | +27.5% | -29.8% | 2025-04-07 | 1.12 | 488 | 49% | +16.5% | -0.5% | 13% | 2% | 152 / 194 | 14.2 | 23 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | storm | +26.7% | -27.8% | 2025-04-07 | 1.13 | 488 | 49% | +16.5% | -0.5% | 13% | 2% | 152 / 194 | 14.2 | 23 |
| Ab10.U75.An30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +25.9% | -29.5% | 2025-04-07 | 1.10 | 499 | 48% | +13.9% | -0.5% | 11% | 1% | 124 / 177 | 13.2 | 23 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.5% | -26.6% | 2026-11-05 | 1.11 | 488 | 49% | +16.5% | -0.5% | 13% | 2% | 152 / 194 | 14.2 | 23 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.0% | -31.3% | 2019-03-06 | 1.00 | 488 | 49% | +16.5% | -0.5% | 13% | 2% | 152 / 194 | 14.2 | 23 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | trend half | +22.6% | -29.5% | 2008-10-27 | 1.03 | 488 | 49% | +16.5% | -0.5% | 13% | 2% | 152 / 194 | 14.2 | 23 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | none | +24.4% | -52.0% | 2008-10-27 | 0.95 | 488 | 49% | +16.5% | -0.5% | 13% | 2% | 152 / 194 | 14.2 | 23 |
| Ab8.U75.An30 | daily | Caution/Exit | drift | storm | +25.6% | -43.2% | 2026-11-25 | 1.05 | 844 | 35% | +6.4% | -3.2% | 6% | 0% | 48 / 89 | 11.0 | 19 |
| Ab8.U75.An30 | daily | Caution/Exit | monthly EW | storm | +25.1% | -42.1% | 2026-11-25 | 1.05 | 844 | 35% | +6.4% | -3.2% | 6% | 0% | 48 / 89 | 11.0 | 19 |
| Ab8.U75.An30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.0% | -35.8% | 2026-11-23 | 1.06 | 724 | 37% | +6.9% | -2.8% | 7% | 0% | 69 / 98 | 10.6 | 19 |
| Ab8.U75.An30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.4% | -31.6% | 2026-11-20 | 1.11 | 478 | 42% | +10.4% | -2.9% | 11% | 0% | 97 / 136 | 9.7 | 19 |
| Ab8.U75.An30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.2% | -28.4% | 2026-11-20 | 1.12 | 478 | 42% | +10.4% | -2.9% | 11% | 0% | 97 / 136 | 9.7 | 19 |
| Ab8.U75.An30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.2% | -28.7% | 2025-04-07 | 1.05 | 415 | 41% | +9.3% | -3.9% | 10% | 0% | 98 / 137 | 8.5 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.3% | -31.6% | 2009-07-10 | 1.08 | 394 | 47% | +13.6% | -1.5% | 12% | 1% | 122 / 165 | 9.7 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.9% | -31.6% | 2009-07-10 | 1.10 | 394 | 47% | +13.6% | -1.5% | 12% | 1% | 122 / 165 | 9.7 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +26.6% | -31.2% | 2009-07-10 | 1.09 | 394 | 47% | +13.6% | -1.8% | 11% | 1% | 122 / 165 | 9.7 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -31.6% | 2009-07-10 | 1.05 | 361 | 43% | +10.3% | -3.2% | 11% | 0% | 112 / 153 | 8.3 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.2% | -27.4% | 2018-12-24 | 1.06 | 394 | 47% | +13.6% | -1.5% | 12% | 1% | 122 / 165 | 9.7 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.1% | -37.2% | 2019-10-22 | 0.94 | 394 | 47% | +13.6% | -1.5% | 12% | 1% | 122 / 165 | 9.7 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.0% | -45.2% | 2009-07-14 | 0.98 | 394 | 47% | +13.6% | -1.5% | 12% | 1% | 122 / 165 | 9.7 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.4% | -63.1% | 2009-07-10 | 0.94 | 394 | 47% | +13.6% | -1.5% | 12% | 1% | 122 / 165 | 9.7 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.3% | -31.6% | 2009-07-10 | 1.23 | 608 | 49% | +17.6% | -0.8% | 13% | 1% | 108 / 153 | 14.0 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.8% | -31.2% | 2009-07-10 | 1.24 | 608 | 48% | +17.2% | -0.7% | 13% | 1% | 108 / 153 | 14.0 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +38.9% | -31.6% | 2009-07-10 | 1.33 | 608 | 49% | +17.6% | -0.8% | 13% | 1% | 108 / 153 | 14.0 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +38.6% | -31.2% | 2009-07-10 | 1.32 | 608 | 48% | +17.2% | -0.7% | 13% | 1% | 108 / 153 | 14.0 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm | +30.2% | -31.6% | 2009-07-10 | 1.23 | 581 | 50% | +20.8% | +0.1% | 15% | 1% | 126 / 169 | 14.7 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm [executed one close later] | +30.6% | -31.2% | 2009-07-10 | 1.24 | 581 | 50% | +20.5% | +0.0% | 14% | 1% | 126 / 169 | 14.7 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells a share 20% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +38.6% | -31.6% | 2009-07-10 | 1.31 | 581 | 50% | +20.8% | +0.1% | 15% | 1% | 126 / 169 | 14.7 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; leash-wait 2 sessions | monthly EW | storm | +31.2% | -31.6% | 2009-07-10 | 1.25 | 598 | 49% | +19.9% | -0.8% | 15% | 1% | 116 / 159 | 14.3 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; leash-wait 2 sessions | monthly EW | storm [executed one close later] | +31.4% | -31.2% | 2009-07-10 | 1.25 | 598 | 49% | +19.8% | -0.3% | 14% | 1% | 116 / 159 | 14.3 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; leash-wait 2 sessions | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.7% | -31.6% | 2009-07-10 | 1.34 | 598 | 49% | +19.9% | -0.8% | 15% | 1% | 116 / 159 | 14.3 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells only once the basket is 15% down | monthly EW | storm | +30.4% | -31.6% | 2009-07-10 | 1.22 | 572 | 51% | +21.1% | +0.3% | 15% | 1% | 128 / 171 | 14.6 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells only once the basket is 15% down | monthly EW | storm [executed one close later] | +30.8% | -31.2% | 2009-07-10 | 1.23 | 572 | 51% | +20.8% | +0.8% | 14% | 1% | 128 / 171 | 14.6 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; room: sells only once the basket is 15% down | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +38.8% | -34.7% | 2010-07-02 | 1.30 | 572 | 51% | +21.1% | +0.3% | 15% | 1% | 128 / 171 | 14.6 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +26.5% | -32.7% | 2009-07-10 | 1.07 | 469 | 47% | +13.2% | -1.9% | 12% | 2% | 131 / 170 | 12.0 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +25.7% | -32.7% | 2009-07-10 | 1.08 | 469 | 47% | +13.2% | -1.9% | 12% | 2% | 131 / 170 | 12.0 | 19 |
| Ab8.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +23.7% | -32.7% | 2009-07-10 | 1.03 | 475 | 45% | +10.7% | -2.5% | 11% | 1% | 119 / 155 | 11.0 | 19 |
| Ab8.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.0% | -32.5% | 2026-11-23 | 0.96 | 374 | 46% | +10.6% | -2.3% | 10% | 1% | 115 / 154 | 8.5 | 19 |
| Ab8.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +23.7% | -30.6% | 2020-04-09 | 0.97 | 374 | 46% | +10.6% | -2.3% | 10% | 1% | 115 / 154 | 8.5 | 19 |
| Ab8.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +22.9% | -31.5% | 2011-11-25 | 0.95 | 346 | 47% | +10.5% | -2.4% | 10% | 1% | 117 / 153 | 8.0 | 19 |
| Ab8.U75.An30 | month-end | Caution/Exit | drift | storm | +29.9% | -29.5% | 2025-04-07 | 1.17 | 409 | 49% | +17.4% | -0.7% | 13% | 2% | 151 / 191 | 11.7 | 19 |
| Ab8.U75.An30 | month-end | Caution/Exit | monthly EW | storm | +28.8% | -27.5% | 2025-04-07 | 1.17 | 409 | 49% | +17.4% | -0.7% | 13% | 2% | 151 / 191 | 11.7 | 19 |
| Ab8.U75.An30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.7% | -29.1% | 2025-04-07 | 1.13 | 418 | 48% | +14.3% | -0.7% | 12% | 1% | 123 / 172 | 10.8 | 19 |
| Ab8.U75.An30 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.3% | -27.4% | 2018-12-24 | 1.14 | 409 | 49% | +17.4% | -0.7% | 13% | 2% | 151 / 191 | 11.7 | 19 |
| Ab8.U75.An30 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.5% | -32.6% | 2019-03-06 | 1.03 | 409 | 49% | +17.4% | -0.7% | 13% | 2% | 151 / 191 | 11.7 | 19 |
| Ab8.U75.An30 | month-end | Caution/Exit | monthly EW | trend half | +24.5% | -29.5% | 2008-10-27 | 1.07 | 409 | 49% | +17.4% | -0.7% | 13% | 2% | 151 / 191 | 11.7 | 19 |
| Ab8.U75.An30 | month-end | Caution/Exit | monthly EW | none | +26.8% | -52.0% | 2008-10-27 | 1.00 | 409 | 49% | +17.4% | -0.7% | 13% | 2% | 151 / 191 | 11.7 | 19 |
| S&P 500 | | | | | +8.7% | -53.9% | 2009-03-09 | 0.52 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Ab10.Q75.An30 | Ab8.Q75.An30 | G15.U75.G67 | Ab10.U75.An30 | Ab8.U75.An30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -38.5% |
| 2009 | +34.6% | +14.2% | +6.7% | +41.7% | +31.2% | -2.6% | +23.5% |
| 2010 | +50.2% | +38.9% | +49.1% | +59.8% | +51.6% | +51.4% | +12.8% |
| 2011 | +7.0% | +7.5% | +5.9% | +2.1% | +0.1% | +2.4% | -0.0% |
| 2012 | +13.0% | +5.3% | +9.7% | +17.4% | +10.5% | +19.6% | +13.4% |
| 2013 | +54.2% | +54.2% | +63.4% | +54.2% | +54.7% | +57.3% | +29.6% |
| 2014 | +17.3% | +18.1% | +22.1% | +14.8% | +17.5% | +20.9% | +11.4% |
| 2015 | +15.6% | +17.6% | +19.2% | +15.5% | +17.3% | +16.6% | -0.7% |
| 2016 | +14.0% | +12.4% | +10.6% | +17.3% | +15.5% | +17.4% | +9.5% |
| 2017 | +63.4% | +71.6% | +77.1% | +57.5% | +59.8% | +64.9% | +19.4% |
| 2018 | +18.9% | +22.7% | +24.2% | +22.4% | +25.1% | +30.6% | -6.2% |
| 2019 | +39.0% | +37.2% | +43.2% | +32.2% | +24.8% | +35.1% | +28.9% |
| 2020 | +102.5% | +106.2% | +117.9% | +66.3% | +70.9% | +99.0% | +16.3% |
| 2021 | +33.9% | +30.4% | +31.0% | +55.8% | +56.8% | +60.1% | +26.9% |
| 2022 | -15.5% | -15.4% | -15.4% | -14.5% | -14.4% | -14.3% | -19.4% |
| 2023 | +38.4% | +40.9% | +44.1% | +50.7% | +47.9% | +58.4% | +24.2% |
| 2024 | +37.9% | +31.4% | +36.6% | +44.0% | +46.9% | +26.4% | +23.3% |
| 2025 | +25.5% | +21.4% | +19.7% | +33.4% | +21.2% | +18.4% | +16.4% |
| 2026 | +10.5% | +17.8% | +8.9% | +10.1% | +17.4% | +8.8% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Ab10.Q75.An30 | Ab8.Q75.An30 | G15.U75.G67 | Ab10.U75.An30 | Ab8.U75.An30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -5.5% | -4.7% | -4.5% | -6.5% | -5.6% | -5.6% | -38.5% |
| 2009 | +39.0% | +32.5% | +30.8% | +45.0% | +29.0% | +32.5% | +23.5% |
| 2010 | +50.7% | +45.7% | +50.0% | +51.4% | +49.3% | +49.6% | +12.8% |
| 2011 | +9.6% | +11.3% | +17.7% | +5.3% | -0.3% | +15.4% | -0.0% |
| 2012 | +17.0% | +13.2% | +11.1% | +20.9% | +17.6% | +18.3% | +13.4% |
| 2013 | +52.6% | +54.3% | +53.2% | +62.3% | +65.8% | +52.1% | +29.6% |
| 2014 | +20.9% | +21.3% | +21.5% | +20.6% | +18.9% | +15.0% | +11.4% |
| 2015 | +18.1% | +18.9% | +21.6% | +13.4% | +13.4% | +16.6% | -0.7% |
| 2016 | +8.1% | +11.4% | +12.9% | +2.5% | +9.7% | +16.9% | +9.5% |
| 2017 | +56.2% | +64.1% | +65.8% | +50.5% | +52.7% | +59.9% | +19.4% |
| 2018 | +15.6% | +19.1% | +20.4% | +18.6% | +26.4% | +30.6% | -6.2% |
| 2019 | +40.9% | +43.6% | +50.2% | +37.9% | +32.9% | +37.5% | +28.9% |
| 2020 | +93.5% | +100.7% | +101.2% | +77.3% | +83.9% | +101.6% | +16.3% |
| 2021 | +28.5% | +24.9% | +27.4% | +36.8% | +35.6% | +36.6% | +26.9% |
| 2022 | -15.3% | -16.3% | -15.6% | -14.2% | -14.6% | -14.8% | -19.4% |
| 2023 | +37.3% | +43.1% | +42.7% | +48.8% | +52.1% | +57.6% | +24.2% |
| 2024 | +49.0% | +45.1% | +55.1% | +46.1% | +44.0% | +47.9% | +23.3% |
| 2025 | +24.5% | +20.8% | +19.4% | +28.0% | +22.8% | +15.6% | +16.4% |
| 2026 | +13.5% | +24.9% | +16.3% | +15.0% | +16.1% | +11.1% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Ab10.Q75.An30 | Ab8.Q75.An30 | G15.U75.G67 | Ab10.U75.An30 | Ab8.U75.An30 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -38.5% |
| 2009 | +34.5% | +16.0% | +7.6% | +41.1% | +32.2% | -2.4% | +23.5% |
| 2010 | +50.9% | +38.4% | +48.3% | +59.6% | +50.4% | +50.6% | +12.8% |
| 2011 | +7.9% | +7.3% | +6.0% | +2.3% | -0.9% | +2.0% | -0.0% |
| 2012 | +12.8% | +5.0% | +9.5% | +17.2% | +10.6% | +19.6% | +13.4% |
| 2013 | +54.7% | +54.7% | +64.3% | +54.9% | +55.5% | +57.9% | +29.6% |
| 2014 | +22.9% | +26.4% | +31.9% | +21.9% | +25.8% | +32.0% | +11.4% |
| 2015 | +14.7% | +16.5% | +18.4% | +14.1% | +15.8% | +15.1% | -0.7% |
| 2016 | +13.1% | +11.7% | +10.0% | +16.2% | +14.6% | +16.4% | +9.5% |
| 2017 | +65.4% | +73.3% | +78.2% | +59.4% | +63.1% | +66.9% | +19.4% |
| 2018 | +19.1% | +22.3% | +24.6% | +21.7% | +25.2% | +31.0% | -6.2% |
| 2019 | +37.4% | +35.7% | +41.5% | +31.5% | +24.3% | +34.4% | +28.9% |
| 2020 | +110.2% | +113.0% | +126.0% | +70.6% | +76.4% | +104.1% | +16.3% |
| 2021 | +34.1% | +31.5% | +32.3% | +55.5% | +58.3% | +61.4% | +26.9% |
| 2022 | -16.0% | -15.7% | -15.7% | -14.9% | -14.6% | -14.5% | -19.4% |
| 2023 | +37.0% | +39.6% | +42.5% | +55.3% | +47.7% | +57.9% | +24.2% |
| 2024 | +36.5% | +29.2% | +35.5% | +39.9% | +43.1% | +23.0% | +23.3% |
| 2025 | +23.7% | +21.3% | +17.5% | +31.8% | +19.5% | +17.3% | +16.4% |
| 2026 | +10.8% | +19.0% | +8.9% | +8.0% | +19.3% | +9.6% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | -1.2% | +47.0% | +135.0% | +36.4% | +61.7% |  | +55.8% |
| G15.Q75.G67 | daily | monthly EW | storm | -0.8% | +48.8% | +132.0% | +38.4% | +58.4% |  | +55.4% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +26.0% | +45.4% | +154.3% | +40.3% | +60.2% |  | +65.2% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +26.5% | +47.4% | +148.8% | +40.4% | +57.3% |  | +64.1% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +25.6% | +48.5% | +155.5% | +38.2% | +58.9% |  | +65.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +25.4% | +50.1% | +147.3% | +39.6% | +56.5% |  | +63.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +14.8% | +46.0% | +145.2% | +41.2% | +53.2% |  | +60.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +25.4% | +61.7% | +137.8% | +37.0% | +56.4% |  | +63.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +25.2% | +59.8% | +138.3% | +37.0% | +54.9% |  | +63.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +18.5% | +58.8% | +125.4% | +33.4% | +45.7% |  | +56.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +20.2% | +54.4% | +142.7% | +39.5% | +49.7% |  | +61.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +20.2% | +58.3% | +150.1% | +39.5% | +51.8% |  | +64.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +20.2% | +59.6% | +141.6% | +38.9% | +51.5% |  | +62.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +20.9% | +51.6% | +136.4% | +32.2% | +51.1% |  | +58.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +24.4% | +31.9% | +111.2% | +35.4% | +40.5% |  | +48.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +23.5% | +15.3% | +79.6% | +31.2% | +25.5% |  | +35.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +25.3% | +36.0% | +121.2% | +33.5% | +44.5% |  | +52.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +25.9% | +59.4% | +170.3% | +44.9% | +65.3% |  | +73.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +31.3% | +20.8% | +86.9% | +30.7% | +32.0% |  | +40.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +33.9% | +28.0% | +109.3% | +39.9% | +29.1% |  | +48.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +34.6% | +20.8% | +79.1% | +28.5% | +32.0% |  | +39.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +25.4% | +22.9% | +109.4% | +30.0% | +26.1% |  | +42.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +53.0% | +85.8% | +242.9% | +51.3% | +96.8% |  | +106.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +45.2% | +60.3% | +154.4% | +31.3% | +71.4% |  | +72.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +47.3% | +62.1% | +154.4% | +36.2% | +58.6% |  | +71.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +25.4% | +45.4% | +123.6% | +39.6% | +55.3% |  | +57.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +25.4% | +48.2% | +140.0% | +39.6% | +59.4% |  | +62.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +25.4% | +63.8% | +168.4% | +39.6% | +87.4% |  | +76.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +25.4% | +50.8% | +157.4% | +39.6% | +63.3% |  | +67.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +25.4% | +66.6% | +187.0% | +39.6% | +91.7% |  | +82.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +25.4% | +67.2% | +182.0% | +39.6% | +96.2% |  | +82.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +25.4% | +63.4% | +141.5% | +39.6% | +49.6% |  | +63.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +25.4% | +90.8% | +170.0% | +39.6% | +69.4% |  | +79.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +25.4% | +91.7% | +186.2% | +39.6% | +68.8% |  | +82.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +25.4% | +94.1% | +183.8% | +39.6% | +77.0% |  | +84.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +46.7% | +50.1% | +147.3% | +36.5% | +56.5% |  | +67.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +46.7% | +85.8% | +242.9% | +36.5% | +96.8% |  | +101.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +25.4% | +85.8% | +242.9% | +39.6% | +96.8% |  | +98.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +53.0% | +50.1% | +147.3% | +51.3% | +56.5% |  | +71.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +53.0% | +50.1% | +147.3% | +84.1% | +56.5% |  | +78.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +11.3% | +50.1% | +147.3% | +38.8% | +56.5% |  | +60.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +53.0% | +50.1% | +147.3% | +51.3% | +56.5% |  | +71.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +53.0% | +50.1% | +147.3% | +79.8% | +56.5% |  | +77.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +51.6% | +50.1% | +147.3% | +61.8% | +56.5% |  | +73.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +51.6% | +85.8% | +242.9% | +61.8% | +96.8% |  | +107.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +51.6% | +85.8% | +242.9% | +96.8% | +96.8% |  | +114.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +10.2% | +85.8% | +242.9% | +43.2% | +96.8% |  | +95.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +51.6% | +85.8% | +242.9% | +61.8% | +96.8% |  | +107.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +51.6% | +85.8% | +242.9% | +92.3% | +96.8% |  | +113.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +36.1% | +49.8% | +159.8% | +53.3% | +68.8% |  | +73.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +51.3% | +52.5% | +179.7% | +73.5% | +89.9% |  | +89.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +54.5% | +63.3% | +201.6% | +83.3% | +94.9% |  | +99.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +57.9% | +74.2% | +222.3% | +87.9% | +96.8% |  | +107.8% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +27.1% | +41.5% | +150.6% | +38.7% | +65.0% |  | +64.6% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +27.1% | +42.5% | +143.9% | +40.6% | +62.9% |  | +63.4% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +27.6% | +51.3% | +167.6% | +45.6% | +71.9% |  | +72.8% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +55.6% | +73.6% | +236.6% | +70.7% | +105.4% |  | +108.4% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +29.9% | +44.1% | +143.0% | +34.9% | +62.1% |  | +62.8% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +30.3% | +44.8% | +139.1% | +35.6% | +59.5% |  | +61.9% |
| G15.Q75.G67 | month-end | drift | storm | +29.3% | +49.8% | +150.2% | +37.3% | +65.3% |  | +66.4% |
| G15.Q75.G67 | month-end | monthly EW | storm | +29.2% | +50.4% | +138.3% | +38.3% | +59.5% |  | +63.1% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +28.0% | +30.3% | +105.0% | +33.4% | +43.0% |  | +47.9% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +26.7% | +12.4% | +75.6% | +28.5% | +27.6% |  | +34.2% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +31.7% | +33.8% | +118.1% | +36.7% | +46.9% |  | +53.4% |
| G15.Q75.G67 | month-end | monthly EW | none | +36.5% | +58.3% | +168.5% | +45.6% | +68.1% |  | +75.4% |
| Ab10.Q75.An30 | daily | drift | storm | +20.1% | +47.2% | +137.2% | +38.8% | +65.9% |  | +61.8% |
| Ab10.Q75.An30 | daily | monthly EW | storm | +19.7% | +49.1% | +133.8% | +41.2% | +61.8% |  | +61.1% |
| Ab10.Q75.An30 | daily, 3-day confirmation | drift | storm | +17.7% | +43.8% | +159.8% | +41.9% | +61.6% |  | +65.0% |
| Ab10.Q75.An30 | daily, 3-day confirmation | monthly EW | storm | +16.5% | +45.8% | +154.1% | +41.9% | +57.8% |  | +63.2% |
| Ab10.Q75.An30 | daily, 5-day confirmation | drift | storm | +8.6% | +46.5% | +158.5% | +40.8% | +58.2% |  | +62.5% |
| Ab10.Q75.An30 | daily, 5-day confirmation | monthly EW | storm | +6.8% | +48.1% | +151.7% | +42.2% | +55.1% |  | +60.8% |
| Ab10.Q75.An30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | -5.5% | +44.6% | +150.3% | +44.1% | +52.0% |  | +57.1% |
| Ab10.Q75.An30 | daily, 5-day confirmation | monthly EW | storm + trend half | +6.4% | +30.1% | +114.4% | +37.9% | +39.2% |  | +45.6% |
| Ab10.Q75.An30 | daily, 5-day confirmation | monthly EW | storm + trend out | +5.8% | +13.8% | +81.8% | +33.7% | +24.3% |  | +31.9% |
| Ab10.Q75.An30 | daily, 5-day confirmation | monthly EW | trend half | +7.1% | +34.2% | +124.6% | +36.0% | +43.2% |  | +49.0% |
| Ab10.Q75.An30 | daily, 5-day confirmation | monthly EW | none | +7.2% | +57.3% | +175.2% | +47.6% | +63.8% |  | +70.2% |
| Ab10.Q75.An30 | daily, 5-day confirmation, list join | drift | storm | +11.4% | +42.8% | +151.8% | +43.1% | +67.7% |  | +63.4% |
| Ab10.Q75.An30 | daily, 5-day confirmation, list join | monthly EW | storm | +9.7% | +43.8% | +145.1% | +45.6% | +65.2% |  | +61.9% |
| Ab10.Q75.An30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +21.2% | +42.2% | +150.1% | +34.9% | +67.0% |  | +63.1% |
| Ab10.Q75.An30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +20.8% | +43.2% | +147.2% | +35.7% | +64.1% |  | +62.2% |
| Ab10.Q75.An30 | month-end | drift | storm | +22.7% | +52.7% | +156.4% | +42.7% | +67.2% |  | +68.3% |
| Ab10.Q75.An30 | month-end | monthly EW | storm | +22.5% | +53.4% | +143.2% | +44.2% | +60.0% |  | +64.7% |
| Ab10.Q75.An30 | month-end | monthly EW | storm + trend half | +22.5% | +32.8% | +108.3% | +39.1% | +45.7% |  | +49.7% |
| Ab10.Q75.An30 | month-end | monthly EW | storm + trend out | +22.5% | +14.5% | +77.7% | +34.1% | +32.0% |  | +36.2% |
| Ab10.Q75.An30 | month-end | monthly EW | trend half | +22.5% | +36.5% | +122.0% | +42.7% | +49.6% |  | +54.7% |
| Ab10.Q75.An30 | month-end | monthly EW | none | +22.5% | +61.8% | +174.8% | +51.9% | +68.5% |  | +75.9% |
| Ab8.Q75.An30 | daily | drift | storm | +13.9% | +52.0% | +148.7% | +39.3% | +46.3% |  | +60.0% |
| Ab8.Q75.An30 | daily | monthly EW | storm | +14.4% | +54.0% | +146.7% | +40.9% | +45.1% |  | +60.2% |
| Ab8.Q75.An30 | daily, 3-day confirmation | drift | storm | -1.4% | +51.0% | +182.1% | +43.3% | +45.0% |  | +64.0% |
| Ab8.Q75.An30 | daily, 3-day confirmation | monthly EW | storm | -1.5% | +53.2% | +177.3% | +43.1% | +43.6% |  | +63.1% |
| Ab8.Q75.An30 | daily, 5-day confirmation | drift | storm | -0.7% | +53.3% | +171.3% | +43.9% | +43.2% |  | +62.2% |
| Ab8.Q75.An30 | daily, 5-day confirmation | monthly EW | storm | -1.6% | +55.1% | +162.8% | +45.5% | +42.2% |  | +60.8% |
| Ab8.Q75.An30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | -11.8% | +50.4% | +159.4% | +47.3% | +39.8% |  | +57.0% |
| Ab8.Q75.An30 | daily, 5-day confirmation | monthly EW | storm + trend half | -0.4% | +35.9% | +123.5% | +41.0% | +27.5% |  | +45.5% |
| Ab8.Q75.An30 | daily, 5-day confirmation | monthly EW | storm + trend out | +0.6% | +18.6% | +89.2% | +36.5% | +13.7% |  | +31.7% |
| Ab8.Q75.An30 | daily, 5-day confirmation | monthly EW | trend half | +0.3% | +40.6% | +134.1% | +39.0% | +31.0% |  | +49.0% |
| Ab8.Q75.An30 | daily, 5-day confirmation | monthly EW | none | -1.2% | +65.4% | +187.3% | +51.0% | +49.9% |  | +70.5% |
| Ab8.Q75.An30 | daily, 5-day confirmation, list join | drift | storm | +5.5% | +52.9% | +156.1% | +44.6% | +56.1% |  | +63.0% |
| Ab8.Q75.An30 | daily, 5-day confirmation, list join | monthly EW | storm | +4.8% | +54.2% | +149.4% | +46.4% | +54.7% |  | +61.9% |
| Ab8.Q75.An30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +9.9% | +48.0% | +157.1% | +33.3% | +44.2% |  | +58.5% |
| Ab8.Q75.An30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +10.7% | +49.6% | +154.4% | +33.3% | +44.2% |  | +58.4% |
| Ab8.Q75.An30 | month-end | drift | storm | +20.7% | +60.1% | +156.2% | +43.5% | +52.2% |  | +66.5% |
| Ab8.Q75.An30 | month-end | monthly EW | storm | +20.6% | +60.8% | +142.1% | +44.0% | +47.1% |  | +62.9% |
| Ab8.Q75.An30 | month-end | monthly EW | storm + trend half | +20.6% | +39.1% | +108.0% | +39.4% | +34.8% |  | +48.4% |
| Ab8.Q75.An30 | month-end | monthly EW | storm + trend out | +20.6% | +19.8% | +77.8% | +34.9% | +22.9% |  | +35.2% |
| Ab8.Q75.An30 | month-end | monthly EW | trend half | +20.6% | +43.0% | +121.0% | +43.0% | +38.4% |  | +53.2% |
| Ab8.Q75.An30 | month-end | monthly EW | none | +20.6% | +69.5% | +172.2% | +51.7% | +55.0% |  | +73.8% |
| G15.U75.G67 | daily | drift | storm | +0.3% | +49.8% | +121.2% | +40.3% | +69.7% |  | +56.3% |
| G15.U75.G67 | daily | monthly EW | storm | +0.3% | +51.1% | +115.3% | +37.9% | +66.4% |  | +54.2% |
| G15.U75.G67 | daily, 3-day confirmation | drift | storm | +30.1% | +38.8% | +123.6% | +53.4% | +74.0% |  | +64.0% |
| G15.U75.G67 | daily, 3-day confirmation | monthly EW | storm | +30.9% | +38.8% | +116.9% | +47.4% | +72.0% |  | +61.2% |
| G15.U75.G67 | daily, 5-day confirmation | drift | storm | +30.9% | +41.9% | +118.0% | +57.1% | +75.1% |  | +64.6% |
| G15.U75.G67 | daily, 5-day confirmation | monthly EW | storm | +31.2% | +42.3% | +112.0% | +52.3% | +73.7% |  | +62.3% |
| G15.U75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +29.4% | +35.2% | +111.0% | +54.6% | +72.4% |  | +60.5% |
| G15.U75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +28.4% | +25.0% | +80.9% | +45.5% | +56.1% |  | +47.2% |
| G15.U75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +25.7% | +9.2% | +53.5% | +38.9% | +39.8% |  | +33.4% |
| G15.U75.G67 | daily, 5-day confirmation | monthly EW | trend half | +28.4% | +28.8% | +95.7% | +45.3% | +60.5% |  | +51.8% |
| G15.U75.G67 | daily, 5-day confirmation | monthly EW | none | +31.2% | +50.8% | +146.8% | +58.9% | +83.2% |  | +74.2% |
| G15.U75.G67 | daily, 5-day confirmation, list join | drift | storm | +33.2% | +41.9% | +113.3% | +52.7% | +75.3% |  | +63.3% |
| G15.U75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +33.7% | +41.3% | +107.7% | +48.1% | +73.1% |  | +60.8% |
| G15.U75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +27.9% | +45.4% | +105.9% | +31.3% | +60.3% |  | +54.2% |
| G15.U75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +28.2% | +44.5% | +99.5% | +30.7% | +57.6% |  | +52.1% |
| G15.U75.G67 | month-end | drift | storm | +34.7% | +46.4% | +130.4% | +51.5% | +71.1% |  | +66.8% |
| G15.U75.G67 | month-end | monthly EW | storm | +34.9% | +46.6% | +121.3% | +50.2% | +65.3% |  | +63.7% |
| G15.U75.G67 | month-end | monthly EW | storm + trend half | +32.3% | +28.1% | +90.2% | +44.0% | +49.7% |  | +48.9% |
| G15.U75.G67 | month-end | monthly EW | storm + trend out | +29.7% | +11.4% | +62.7% | +37.8% | +35.0% |  | +35.3% |
| G15.U75.G67 | month-end | monthly EW | trend half | +36.1% | +31.5% | +102.5% | +49.4% | +53.6% |  | +54.6% |
| G15.U75.G67 | month-end | monthly EW | none | +42.6% | +54.1% | +149.6% | +59.0% | +73.9% |  | +75.8% |
| Ab10.U75.An30 | daily | drift | storm | +25.5% | +47.0% | +122.6% | +40.9% | +53.9% |  | +58.0% |
| Ab10.U75.An30 | daily | monthly EW | storm | +24.8% | +48.4% | +116.4% | +40.5% | +48.8% |  | +55.8% |
| Ab10.U75.An30 | daily, 3-day confirmation | drift | storm | +24.0% | +34.9% | +131.2% | +46.1% | +59.2% |  | +59.1% |
| Ab10.U75.An30 | daily, 3-day confirmation | monthly EW | storm | +23.5% | +35.1% | +123.7% | +44.0% | +54.4% |  | +56.1% |
| Ab10.U75.An30 | daily, 5-day confirmation | drift | storm | +23.0% | +34.0% | +126.0% | +49.3% | +59.9% |  | +58.4% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm | +22.1% | +34.3% | +118.6% | +49.4% | +57.0% |  | +56.3% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +22.9% | +26.8% | +115.9% | +51.0% | +55.3% |  | +54.4% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm + trend half | +18.5% | +17.3% | +86.6% | +42.9% | +40.4% |  | +41.1% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm + trend out | +14.9% | +2.1% | +58.3% | +36.5% | +25.1% |  | +27.4% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | trend half | +18.5% | +21.0% | +101.8% | +41.2% | +44.3% |  | +45.4% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | none | +22.1% | +42.4% | +154.5% | +58.3% | +65.6% |  | +68.6% |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | drift | storm | +26.8% | +37.1% | +114.4% | +50.7% | +60.7% |  | +57.9% |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | monthly EW | storm | +26.0% | +36.6% | +106.8% | +50.6% | +57.6% |  | +55.5% |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +19.5% | +38.0% | +124.8% | +30.9% | +49.2% |  | +52.5% |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +19.0% | +37.7% | +118.0% | +31.1% | +45.2% |  | +50.2% |
| Ab10.U75.An30 | month-end | drift | storm | +18.3% | +41.1% | +130.9% | +54.0% | +62.0% |  | +61.3% |
| Ab10.U75.An30 | month-end | monthly EW | storm | +18.4% | +41.1% | +118.7% | +53.5% | +54.8% |  | +57.3% |
| Ab10.U75.An30 | month-end | monthly EW | storm + trend half | +18.4% | +23.3% | +88.0% | +46.9% | +40.0% |  | +43.3% |
| Ab10.U75.An30 | month-end | monthly EW | storm + trend out | +18.4% | +7.3% | +60.8% | +40.4% | +25.9% |  | +30.6% |
| Ab10.U75.An30 | month-end | monthly EW | trend half | +18.4% | +26.5% | +100.4% | +52.4% | +43.6% |  | +48.3% |
| Ab10.U75.An30 | month-end | monthly EW | none | +18.4% | +48.2% | +147.3% | +62.4% | +62.8% |  | +67.8% |
| Ab8.U75.An30 | daily | drift | storm | +18.4% | +51.2% | +150.7% | +45.0% | +41.7% |  | +61.4% |
| Ab8.U75.An30 | daily | monthly EW | storm | +19.0% | +52.3% | +146.1% | +44.0% | +38.5% |  | +60.0% |
| Ab8.U75.An30 | daily, 3-day confirmation | drift | storm | +2.8% | +39.9% | +164.8% | +55.1% | +39.8% |  | +60.5% |
| Ab8.U75.An30 | daily, 3-day confirmation | monthly EW | storm | +3.0% | +40.1% | +158.5% | +52.0% | +37.4% |  | +58.2% |
| Ab8.U75.An30 | daily, 5-day confirmation | drift | storm | -10.0% | +44.2% | +151.1% | +59.6% | +41.7% |  | +57.3% |
| Ab8.U75.An30 | daily, 5-day confirmation | monthly EW | storm | -10.2% | +44.9% | +145.2% | +60.0% | +40.4% |  | +56.1% |
| Ab8.U75.An30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | -8.7% | +36.8% | +140.5% | +61.5% | +39.6% |  | +53.9% |
| Ab8.U75.An30 | daily, 5-day confirmation | monthly EW | storm + trend half | -6.1% | +27.6% | +107.7% | +53.2% | +25.0% |  | +41.5% |
| Ab8.U75.An30 | daily, 5-day confirmation | monthly EW | storm + trend out | -2.4% | +11.8% | +74.8% | +46.6% | +11.0% |  | +28.3% |
| Ab8.U75.An30 | daily, 5-day confirmation | monthly EW | trend half | -6.1% | +31.7% | +124.6% | +51.0% | +28.5% |  | +46.0% |
| Ab8.U75.An30 | daily, 5-day confirmation | monthly EW | none | -10.2% | +54.1% | +185.4% | +68.8% | +48.1% |  | +69.2% |
| Ab8.U75.An30 | daily, 5-day confirmation, list join | drift | storm | -4.3% | +44.6% | +130.2% | +59.3% | +49.4% |  | +55.8% |
| Ab8.U75.An30 | daily, 5-day confirmation, list join | monthly EW | storm | -4.3% | +44.3% | +123.4% | +59.0% | +46.8% |  | +53.9% |
| Ab8.U75.An30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +9.9% | +39.7% | +144.2% | +35.5% | +36.4% |  | +53.1% |
| Ab8.U75.An30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +10.7% | +40.7% | +137.9% | +35.3% | +35.5% |  | +52.0% |
| Ab8.U75.An30 | month-end | drift | storm | +21.6% | +47.1% | +149.0% | +60.2% | +46.6% |  | +64.9% |
| Ab8.U75.An30 | month-end | monthly EW | storm | +21.6% | +46.0% | +135.9% | +59.3% | +40.9% |  | +60.7% |
| Ab8.U75.An30 | month-end | monthly EW | storm + trend half | +21.6% | +27.6% | +101.4% | +53.6% | +27.9% |  | +46.4% |
| Ab8.U75.An30 | month-end | monthly EW | storm + trend out | +21.6% | +11.0% | +71.1% | +48.0% | +15.5% |  | +33.4% |
| Ab8.U75.An30 | month-end | monthly EW | trend half | +21.6% | +31.1% | +114.1% | +59.4% | +31.2% |  | +51.5% |
| Ab8.U75.An30 | month-end | monthly EW | none | +21.6% | +53.8% | +165.2% | +68.6% | +48.2% |  | +71.5% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -4.4% | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm [executed one close later] | -7.2% | -25.8% | -23.5% | -23.8% | -28.4% | -27.4% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -4.4% | -25.0% | -24.1% | -22.8% | -26.3% | -24.0% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -4.4% | -25.5% | -24.1% | -22.9% | -26.3% | -24.0% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -4.4% | -23.2% | -24.4% | -26.2% | -27.6% | -31.0% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -4.4% | -24.0% | -24.9% | -27.6% | -27.1% | -29.6% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -4.4% | -26.9% | -24.8% | -26.4% | -26.1% | -32.5% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -4.4% | -26.5% | -24.7% | -25.2% | -25.4% | -29.2% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -4.4% | -26.3% | -24.6% | -25.2% | -27.1% | -29.2% |
| G15.Q75.G67 | storm + trend half | -2.2% | -26.4% | -20.5% | -23.5% | -24.2% | -25.3% |
| G15.Q75.G67 | storm + trend out | 0.0% | -28.6% | -16.0% | -23.5% | -21.6% | -24.2% |
| G15.Q75.G67 | trend half | -27.5% | -28.3% | -25.5% | -28.5% | -24.6% | -25.3% |
| G15.Q75.G67 | none | -48.9% | -28.8% | -34.7% | -32.0% | -27.6% | -28.0% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -4.4% | -19.4% | -16.1% | -22.3% | -20.4% | -20.5% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -4.4% | -20.2% | -18.4% | -23.5% | -23.2% | -26.0% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -14.1% | -19.4% | -16.1% | -28.2% | -20.4% | -20.5% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -4.4% | -22.6% | -20.6% | -18.3% | -20.9% | -14.3% |
| G15.Q75.G67 | storm, V-shape 2x all | -4.4% | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -4.4% | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -4.4% | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm + V 1x all | -4.4% | -24.9% | -24.9% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm + V 2x top-quartile | -4.4% | -24.9% | -24.9% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm + V 2x all | -4.4% | -24.9% | -24.9% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm + V 3x top-quartile | -4.4% | -24.9% | -24.9% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -4.4% | -24.9% | -24.9% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm + V stop-sized all | -4.4% | -24.9% | -24.9% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -4.4% | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm + V 2x all, index exit | -4.4% | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -4.4% | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -4.4% | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -4.4% | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -4.4% | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm, 2x in V windows | -4.4% | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -4.4% | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -4.4% | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -4.4% | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -4.4% | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -4.4% | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -4.4% | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -4.4% | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -4.4% | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -4.4% | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -4.4% | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -4.4% | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | -4.4% | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | -4.4% | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | -4.4% | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | -4.4% | -24.9% | -25.1% | -23.5% | -26.9% | -28.0% |
| Ab10.Q75.An30 | storm | -4.4% | -24.9% | -24.9% | -23.5% | -26.4% | -28.0% |
| Ab10.Q75.An30 | storm [executed one close later] | -7.2% | -25.8% | -23.3% | -24.1% | -28.1% | -27.4% |
| Ab10.Q75.An30 | storm + trend half | -2.2% | -26.4% | -20.4% | -23.5% | -23.6% | -25.3% |
| Ab10.Q75.An30 | storm + trend out | 0.0% | -28.6% | -15.8% | -23.5% | -20.9% | -24.2% |
| Ab10.Q75.An30 | trend half | -27.0% | -28.3% | -26.4% | -28.5% | -23.9% | -25.3% |
| Ab10.Q75.An30 | none | -48.1% | -28.9% | -36.5% | -32.1% | -27.1% | -28.0% |
| Ab8.Q75.An30 | storm | -4.4% | -25.3% | -24.4% | -23.5% | -25.6% | -28.0% |
| Ab8.Q75.An30 | storm [executed one close later] | -7.2% | -27.1% | -22.5% | -24.1% | -27.1% | -27.4% |
| Ab8.Q75.An30 | storm + trend half | -2.2% | -27.6% | -19.9% | -23.5% | -23.0% | -25.3% |
| Ab8.Q75.An30 | storm + trend out | 0.0% | -30.6% | -15.5% | -23.5% | -20.6% | -24.2% |
| Ab8.Q75.An30 | trend half | -27.5% | -28.8% | -25.1% | -28.5% | -23.3% | -25.3% |
| Ab8.Q75.An30 | none | -48.7% | -27.9% | -34.4% | -32.1% | -26.2% | -28.0% |
| G15.U75.G67 | storm | -4.4% | -24.4% | -23.8% | -21.0% | -26.3% | -26.4% |
| G15.U75.G67 | storm [executed one close later] | -7.2% | -25.1% | -22.3% | -21.7% | -27.9% | -25.5% |
| G15.U75.G67 | storm + trend half | -2.2% | -26.4% | -20.1% | -21.0% | -23.6% | -23.3% |
| G15.U75.G67 | storm + trend out | 0.0% | -29.1% | -16.5% | -21.0% | -21.0% | -22.9% |
| G15.U75.G67 | trend half | -31.5% | -28.1% | -25.3% | -27.7% | -24.0% | -23.3% |
| G15.U75.G67 | none | -54.3% | -27.9% | -33.9% | -35.3% | -27.0% | -26.4% |
| Ab10.U75.An30 | storm | -4.4% | -24.0% | -23.7% | -20.6% | -26.9% | -25.5% |
| Ab10.U75.An30 | storm [executed one close later] | -7.2% | -25.1% | -22.1% | -21.1% | -28.4% | -24.6% |
| Ab10.U75.An30 | storm + trend half | -2.2% | -25.8% | -20.0% | -20.6% | -24.0% | -22.8% |
| Ab10.U75.An30 | storm + trend out | 0.0% | -28.3% | -16.4% | -20.6% | -21.3% | -22.8% |
| Ab10.U75.An30 | trend half | -29.8% | -27.6% | -25.2% | -27.8% | -24.4% | -22.8% |
| Ab10.U75.An30 | none | -51.9% | -27.7% | -33.7% | -35.0% | -27.6% | -25.5% |
| Ab8.U75.An30 | storm | -4.4% | -24.0% | -22.0% | -21.1% | -24.9% | -25.5% |
| Ab8.U75.An30 | storm [executed one close later] | -7.2% | -25.4% | -19.8% | -21.3% | -26.8% | -24.6% |
| Ab8.U75.An30 | storm + trend half | -2.2% | -27.4% | -18.7% | -21.1% | -22.0% | -22.8% |
| Ab8.U75.An30 | storm + trend out | 0.0% | -31.5% | -15.5% | -21.1% | -19.1% | -22.8% |
| Ab8.U75.An30 | trend half | -29.8% | -28.6% | -24.3% | -27.9% | -22.4% | -22.8% |
| Ab8.U75.An30 | none | -51.9% | -26.7% | -32.8% | -33.9% | -25.6% | -25.5% |
| exposure: storm (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.11 | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.52 | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.13 | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.16 | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -48.8% | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +45.0% | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.9% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 39; median capture 35%, median share of time held 39%, median round trips 6, median re-buy price vs the previous exit +24.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -16%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 5 | 15% | +25288% | +7% | 1% | -48% | -16% | +67% | +370% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 17 | 38% | +7747% | +20% | 4% | -69% | -28% | +37% | +26% |
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 5 | 21% | +6859% | -6% | -1% | -66% | -15% | +13% | +194% |
| NFLX | 2009-10-28 → 2021-04-27 | 11.5 | 6 | 39% | +6510% | +766% | 52% | -82% | -19% | +283% | +47% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 10 | 32% | +3268% | +115% | 22% | -64% | -17% | +97% | +19% |
| AXON | 2014-01-14 → 2025-03-05 | 11.1 | 9 | 30% | +2860% | +5% | 2% | -59% | -27% | +45% | +20% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 12 | 28% | +2740% | -36% | -13% | -54% | -18% | +42% | +20% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 9 | 28% | +2436% | +144% | 28% | -66% | -22% | +67% | +21% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 13 | 44% | +1826% | +137% | 29% | -51% | -19% | +83% | +19% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 21% | +1825% | +270% | 44% | -61% | -9% | +322% | +60% |
| ULTA | 2010-02-26 → 2019-08-20 | 9.5 | 10 | 65% | +1682% | +318% | 50% | -39% | -23% | +250% | +19% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 52% | +1578% | +182% | 37% | -51% | -14% | +104% | +19% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| NOVO-B.CO | 2010-12-30 → 2024-09-24 | 13.7 | 2 | 12% | +1367% | +31% | 10% | -46% | -4% | +36% | +1021% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 50% | +1331% | +50% | 15% | -48% | -14% | +46% | +50% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| SHOP.TO | 2017-11-15 → 2026-01-26 | 8.2 | 8 | 39% | +1291% | +122% | 30% | -85% | -23% | +137% | +24% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 4 | 11% | +1250% | +9% | 3% | -58% | -9% | +23% | +83% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 48% | +1178% | +180% | 40% | -48% | -23% | +105% | +27% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 17% | +1130% | +4% | 2% | -56% | -13% | +14% | +237% |
| GOOGL | 2009-08-06 → 2022-01-24 | 12.5 | 9 | 49% | +1061% | +128% | 34% | -31% | -15% | +74% | +15% |
| FIX | 2023-06-15 → 2026-08-07 | 3.1 | 3 | 89% | +953% | +586% | 82% | -46% | -5% | +240% | +24% |
| TDG | 2008-01-03 → 2016-12-14 | 8.9 | 5 | 74% | +936% | +600% | 83% | -47% | -10% | +227% | +14% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 54% | +856% | +84% | 27% | -37% | -21% | +43% | +30% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 43; median capture 38%, median share of time held 46%, median round trips 8, median re-buy price vs the previous exit +20.4% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 7 | 20% | +25288% | +9% | 2% | -48% | -17% | +67% | +32% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 20 | 47% | +7747% | +50% | 9% | -69% | -28% | +75% | +18% |
| NFLX | 2009-10-28 → 2022-01-05 | 12.2 | 7 | 39% | +7320% | +671% | 47% | -82% | -19% | +283% | +37% |
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 5 | 31% | +6859% | +77% | 13% | -66% | -15% | +80% | +136% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| BKNG | 2008-05-30 → 2025-10-02 | 17.3 | 15 | 41% | +3990% | +159% | 26% | -66% | -22% | +67% | +19% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 11 | 34% | +3268% | +96% | 19% | -64% | -17% | +97% | +18% |
| AXON | 2014-01-14 → 2025-03-05 | 11.1 | 9 | 30% | +2860% | +5% | 2% | -59% | -27% | +45% | +20% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 14 | 36% | +2740% | -24% | -8% | -54% | -18% | +42% | +20% |
| MPWR | 2015-11-03 → 2026-07-22 | 10.7 | 9 | 63% | +2341% | +432% | 52% | -52% | -19% | +122% | +21% |
| TDG | 2008-01-03 → 2020-03-11 | 12.2 | 7 | 70% | +2223% | +871% | 72% | -47% | -10% | +255% | +11% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 46% | +1826% | +65% | 17% | -51% | -19% | +83% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 21% | +1825% | +270% | 44% | -61% | -9% | +322% | +60% |
| HEI | 2011-12-02 → 2026-12-31 | 15.1 | 11 | 45% | +1784% | +274% | 45% | -58% | -14% | +147% | +14% |
| ULTA | 2010-02-26 → 2019-08-20 | 9.5 | 11 | 68% | +1682% | +268% | 45% | -39% | -23% | +250% | +18% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| SHOP.TO | 2017-11-15 → 2026-12-31 | 9.1 | 9 | 36% | +1638% | +157% | 33% | -85% | -23% | +137% | +21% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| PANW | 2014-02-07 → 2025-11-26 | 11.8 | 11 | 48% | +1591% | +110% | 26% | -48% | -23% | +105% | +24% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 52% | +1578% | +182% | 37% | -51% | -14% | +104% | +19% |
| ASML.AS | 2012-02-14 → 2024-07-30 | 12.5 | 7 | 34% | +1577% | +105% | 25% | -56% | -13% | +116% | +26% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 6 | 24% | +1555% | +105% | 25% | -64% | -9% | +55% | +16% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| NOVO-B.CO | 2010-12-30 → 2024-09-24 | 13.7 | 3 | 20% | +1367% | +58% | 17% | -46% | -4% | +36% | +303% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +310% | 56% | -47% | -10% | +77% | +17% |
| GOOGL | 2009-08-06 → 2022-01-24 | 12.5 | 10 | 55% | +1061% | +130% | 34% | -31% | -15% | +74% | +16% |
| UTHR | 2008-06-27 → 2026-07-01 | 18.0 | 8 | 24% | +1035% | +142% | 36% | -60% | -8% | +59% | +31% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 55; median capture 41%, median share of time held 52%, median round trips 4, median re-buy price vs the previous exit +49.4% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-12-31 | 16.4 | 3 | 34% | +26942% | +617% | 35% | -48% | -3% | +352% | +537% |
| TDG | 2008-01-03 → 2025-10-31 | 17.8 | 6 | 52% | +7812% | +731% | 48% | -63% | -10% | +322% | +22% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 12 | 67% | +7747% | +984% | 55% | -69% | -16% | +489% | +14% |
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 4 | 60% | +6859% | +174% | 24% | -66% | -23% | +296% | +249% |
| NFLX | 2009-10-28 → 2021-04-27 | 11.5 | 6 | 66% | +6510% | +558% | 45% | -82% | -10% | +149% | +34% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 61% | +4069% | +1600% | 76% | -52% | -27% | +574% | +61% |
| BKNG | 2008-05-30 → 2025-10-31 | 17.4 | 5 | 45% | +3729% | +849% | 62% | -66% | -22% | +886% | +17% |
| AMZN | 2008-01-02 → 2021-12-30 | 14.0 | 8 | 57% | +3404% | +406% | 46% | -64% | -17% | +165% | +19% |
| NVMI.TA | 2016-05-11 → 2026-09-30 | 10.4 | 3 | 55% | +3206% | +140% | 25% | -52% | -19% | +116% | +273% |
| AXON | 2014-01-14 → 2026-06-30 | 12.5 | 6 | 56% | +3002% | +77% | 17% | -60% | -44% | +167% | +40% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 3 | 18% | +2893% | +78% | 17% | -54% | +0% | +45% | +388% |
| MNST | 2009-03-16 → 2026-12-31 | 17.8 | 5 | 19% | +2816% | -20% | -7% | -48% | -12% | +2% | +170% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 8 | 45% | +2740% | +152% | 28% | -54% | -18% | +381% | +13% |
| CPRT | 2009-08-18 → 2025-03-05 | 15.5 | 3 | 32% | +2380% | +276% | 41% | -44% | -5% | +292% | +178% |
| ULTA | 2010-02-26 → 2023-08-31 | 13.5 | 7 | 58% | +2190% | +401% | 51% | -65% | -23% | +401% | +28% |
| CDNS | 2012-11-07 → 2024-10-31 | 12.0 | 2 | 9% | +2062% | -8% | -3% | -32% | -12% | +4% | +2249% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 8 | 71% | +1826% | +474% | 59% | -51% | -25% | +243% | +16% |
| ODFL | 2012-03-06 → 2023-06-30 | 11.3 | 2 | 35% | +1816% | +165% | 33% | -38% | +18% | +124% | +623% |
| META | 2013-08-15 → 2025-12-31 | 12.4 | 8 | 60% | +1718% | +234% | 42% | -77% | -15% | +134% | +25% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 11 | 63% | +1668% | +301% | 48% | -70% | -9% | +141% | +19% |
| MA | 2009-08-11 → 2021-01-21 | 11.4 | 3 | 34% | +1648% | +169% | 35% | -41% | +10% | +61% | +159% |
| URI | 2012-12-24 → 2025-06-30 | 12.5 | 4 | 35% | +1622% | +100% | 24% | -64% | -9% | +64% | +17% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| SHOP.TO | 2017-10-20 → 2026-12-31 | 9.2 | 2 | 71% | +1551% | +853% | 80% | -85% | +45% | +555% | +73% |
| ISRG | 2008-02-07 → 2025-10-31 | 17.7 | 6 | 29% | +1510% | +82% | 22% | -76% | -13% | +36% | +17% |
| NOW | 2014-01-14 → 2025-09-30 | 11.7 | 6 | 72% | +1497% | +788% | 79% | -51% | -14% | +602% | +16% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 7 | 71% | +1443% | +301% | 51% | -48% | -23% | +178% | +26% |
| TSLA | 2014-02-13 → 2022-11-30 | 8.8 | 3 | 51% | +1363% | +260% | 48% | -61% | -9% | +261% | +105% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| SMCI | 2014-06-11 → 2025-04-30 | 10.9 | 3 | 37% | +1307% | +229% | 45% | -85% | +5% | +158% | +131% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 49; median capture 39%, median share of time held 50%, median round trips 4, median re-buy price vs the previous exit +35.2% (100% of re-entries above the exit price), median worst stock drawdown in the span -58% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-12-31 | 16.4 | 3 | 24% | +26942% | +143% | 16% | -48% | -3% | +63% | +994% |
| TDG | 2008-01-03 → 2025-10-31 | 17.8 | 5 | 43% | +7812% | +664% | 47% | -63% | -12% | +322% | +14% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 13 | 65% | +7747% | +811% | 51% | -69% | -16% | +196% | +17% |
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 4 | 49% | +6859% | -19% | -5% | -66% | -41% | +54% | +360% |
| NFLX | 2009-10-28 → 2021-04-27 | 11.5 | 6 | 66% | +6510% | +558% | 45% | -82% | -10% | +149% | +34% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 60% | +4069% | +1353% | 72% | -52% | -27% | +406% | +25% |
| BKNG | 2008-05-30 → 2025-10-02 | 17.3 | 5 | 44% | +3990% | +914% | 62% | -66% | -22% | +886% | +17% |
| AMZN | 2008-01-02 → 2021-12-30 | 14.0 | 8 | 57% | +3404% | +406% | 46% | -64% | -17% | +165% | +19% |
| AXON | 2014-01-14 → 2026-06-30 | 12.5 | 7 | 50% | +3002% | -9% | -3% | -60% | -44% | +167% | +67% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 3 | 18% | +2893% | +78% | 17% | -54% | +0% | +45% | +388% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 8 | 39% | +2740% | +42% | 10% | -54% | -18% | +170% | +13% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 11 | 61% | +1826% | +220% | 39% | -51% | -19% | +111% | +16% |
| ODFL | 2012-03-06 → 2023-06-30 | 11.3 | 3 | 32% | +1816% | +145% | 30% | -38% | -6% | +119% | +316% |
| ULTA | 2010-02-26 → 2019-08-20 | 9.5 | 6 | 75% | +1682% | +443% | 59% | -39% | -23% | +401% | +26% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 13 | 57% | +1668% | +249% | 44% | -70% | -9% | +142% | +18% |
| SHOP.TO | 2017-11-15 → 2026-12-31 | 9.1 | 4 | 64% | +1638% | +548% | 65% | -85% | -3% | +286% | +31% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| PANW | 2014-02-07 → 2025-04-30 | 11.2 | 8 | 57% | +1606% | +299% | 49% | -48% | -23% | +130% | +27% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| ISRG | 2008-02-07 → 2025-10-31 | 17.7 | 6 | 23% | +1510% | +35% | 11% | -76% | -13% | +36% | +17% |
| URI | 2012-12-24 → 2024-12-31 | 12.0 | 5 | 19% | +1503% | +48% | 14% | -64% | -9% | +55% | +48% |
| NOW | 2014-01-14 → 2025-09-30 | 11.7 | 6 | 67% | +1497% | +609% | 71% | -51% | -14% | +602% | +19% |
| TSLA | 2014-02-13 → 2022-11-30 | 8.8 | 3 | 51% | +1363% | +260% | 48% | -61% | -9% | +261% | +105% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| SMCI | 2014-06-11 → 2025-04-30 | 10.9 | 3 | 37% | +1307% | +229% | 45% | -85% | +5% | +158% | +131% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 69% | +1303% | +575% | 72% | -58% | -16% | +176% | +20% |
| HEI | 2011-11-03 → 2024-12-24 | 13.1 | 5 | 25% | +1244% | -6% | -2% | -58% | -24% | +23% | +90% |
| CPRT | 2009-08-18 → 2021-01-26 | 11.4 | 3 | 27% | +1156% | +133% | 33% | -44% | -5% | +100% | +172% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 22% | +1130% | -33% | -16% | -56% | -26% | +7% | +237% |
| APO | 2013-06-21 → 2025-03-06 | 11.7 | 3 | 32% | +1112% | +165% | 39% | -57% | +12% | +90% | +149% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 45; median capture 36%, median share of time held 44%, median round trips 5, median re-buy price vs the previous exit +28.9% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 4 | 16% | +25288% | +32% | 5% | -48% | -12% | +74% | +707% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 14 | 47% | +7747% | +352% | 35% | -69% | -23% | +118% | +14% |
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 6 | 34% | +6859% | -30% | -8% | -66% | -17% | +13% | +92% |
| NFLX | 2009-10-28 → 2021-04-27 | 11.5 | 6 | 61% | +6510% | +354% | 36% | -82% | -10% | +151% | +33% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +329% | 39% | -52% | -27% | +191% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 9 | 39% | +3999% | +66% | 14% | -59% | -27% | +101% | +20% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 9 | 44% | +3268% | +262% | 37% | -64% | -17% | +142% | +18% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 34% | +2740% | +3% | 1% | -54% | -34% | +108% | +17% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 33% | +2436% | +385% | 49% | -66% | -22% | +412% | +22% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 22% | +2059% | -36% | -14% | -73% | -34% | +34% | +1100% |
| TSLA | 2014-02-13 → 2022-08-31 | 8.5 | 3 | 41% | +1971% | +373% | 51% | -61% | -9% | +411% | +112% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 12 | 53% | +1826% | +189% | 36% | -51% | -19% | +104% | +17% |
| ODFL | 2012-03-06 → 2023-06-30 | 11.3 | 3 | 28% | +1816% | +164% | 33% | -38% | -6% | +136% | +289% |
| ULTA | 2010-02-26 → 2019-08-20 | 9.5 | 6 | 69% | +1682% | +588% | 67% | -39% | -23% | +389% | +26% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 8 | 58% | +1578% | +422% | 59% | -51% | -14% | +474% | +19% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 5 | 19% | +1555% | +53% | 15% | -64% | -9% | +55% | +48% |
| NOVO-B.CO | 2010-12-30 → 2024-09-24 | 13.7 | 2 | 12% | +1367% | +31% | 10% | -46% | -4% | +36% | +1021% |
| SMCI | 2014-06-11 → 2024-11-29 | 10.5 | 3 | 25% | +1341% | +251% | 47% | -85% | +7% | +158% | +125% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 62% | +1331% | +5% | 2% | -48% | -14% | +15% | +70% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 59% | +1303% | +378% | 59% | -58% | -16% | +140% | +23% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 5 | 19% | +1250% | +25% | 9% | -58% | -9% | +23% | +82% |
| SHOP.TO | 2017-11-15 → 2026-01-30 | 8.2 | 5 | 54% | +1249% | +699% | 80% | -85% | -23% | +661% | +21% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 7 | 59% | +1178% | +284% | 53% | -48% | -23% | +130% | +26% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +319% | 57% | -47% | -10% | +81% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 17% | +1130% | +4% | 2% | -56% | -13% | +14% | +237% |
| GOOGL | 2009-08-06 → 2022-01-24 | 12.5 | 9 | 49% | +1061% | +128% | 34% | -31% | -15% | +74% | +15% |
| XYZ | 2016-12-13 → 2021-12-31 | 5.0 | 4 | 80% | +1048% | +262% | 53% | -62% | -45% | +340% | +32% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 46; median capture 38%, median share of time held 44%, median round trips 5, median re-buy price vs the previous exit +29.3% (100% of re-entries above the exit price), median worst stock drawdown in the span -55% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 4 | 16% | +25288% | +32% | 5% | -48% | -12% | +74% | +707% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 14 | 47% | +7747% | +352% | 35% | -69% | -23% | +118% | +14% |
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 6 | 33% | +6859% | -26% | -7% | -66% | -16% | +13% | +92% |
| NFLX | 2009-10-28 → 2021-04-27 | 11.5 | 6 | 55% | +6510% | +625% | 47% | -82% | -10% | +216% | +69% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +329% | 39% | -52% | -27% | +191% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 9 | 39% | +3999% | +66% | 14% | -59% | -27% | +101% | +20% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 9 | 44% | +3268% | +262% | 37% | -64% | -17% | +142% | +18% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 22% | +3042% | +665% | 59% | -72% | +27% | +158% | +125% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 34% | +2740% | +3% | 1% | -54% | -34% | +108% | +17% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 33% | +2436% | +385% | 49% | -66% | -22% | +412% | +22% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 12 | 53% | +1826% | +189% | 36% | -51% | -19% | +104% | +17% |
| ODFL | 2012-03-06 → 2023-06-30 | 11.3 | 3 | 28% | +1816% | +164% | 33% | -38% | -6% | +136% | +289% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 39% | +1738% | +320% | 49% | -61% | -9% | +353% | +112% |
| ULTA | 2010-02-26 → 2019-08-20 | 9.5 | 6 | 69% | +1682% | +588% | 67% | -39% | -23% | +389% | +26% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 8 | 58% | +1578% | +422% | 59% | -51% | -14% | +474% | +19% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 5 | 19% | +1555% | +53% | 15% | -64% | -9% | +55% | +48% |
| NOVO-B.CO | 2010-12-30 → 2024-09-24 | 13.7 | 2 | 12% | +1367% | +31% | 10% | -46% | -4% | +36% | +1021% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 56% | +1303% | +298% | 52% | -58% | -16% | +140% | +23% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 5 | 19% | +1250% | +25% | 9% | -58% | -9% | +23% | +82% |
| SHOP.TO | 2017-11-15 → 2026-01-30 | 8.2 | 5 | 54% | +1249% | +699% | 80% | -85% | -23% | +661% | +21% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 7 | 59% | +1178% | +284% | 53% | -48% | -23% | +130% | +26% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +319% | 57% | -47% | -10% | +81% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 17% | +1130% | +4% | 2% | -56% | -13% | +14% | +237% |
| XYZ | 2016-12-13 → 2021-12-16 | 5.0 | 5 | 74% | +1079% | +192% | 43% | -62% | -45% | +317% | +30% |
| GOOGL | 2009-08-06 → 2022-01-24 | 12.5 | 9 | 49% | +1061% | +128% | 34% | -31% | -15% | +74% | +15% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 45; median capture 34%, median share of time held 42%, median round trips 5, median re-buy price vs the previous exit +29.9% (100% of re-entries above the exit price), median worst stock drawdown in the span -57% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| AVGO | 2010-08-20 → 2026-08-20 | 16.0 | 5 | 25% | +25288% | +174% | 18% | -48% | -12% | +107% | +217% |
| MELI | 2009-07-24 → 2025-08-14 | 16.1 | 17 | 44% | +7747% | +92% | 15% | -69% | -28% | +75% | +20% |
| NVDA | 2017-03-17 → 2026-11-05 | 9.6 | 6 | 41% | +6859% | +90% | 15% | -66% | -16% | +161% | +92% |
| NFLX | 2009-10-28 → 2021-04-27 | 11.5 | 6 | 54% | +6510% | +636% | 48% | -82% | -10% | +216% | +69% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +346% | 40% | -52% | -27% | +191% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 11 | 34% | +3999% | -17% | -5% | -59% | -27% | +45% | +31% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 9 | 36% | +3268% | +149% | 26% | -64% | -17% | +139% | +30% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 22% | +3042% | +665% | 59% | -72% | +27% | +158% | +125% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 40% | +2740% | +73% | 16% | -54% | -34% | +251% | +17% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 32% | +2436% | +434% | 52% | -66% | -22% | +464% | +20% |
| ULTA | 2010-02-26 → 2023-05-31 | 13.3 | 7 | 53% | +2161% | +502% | 58% | -65% | -23% | +384% | +30% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 15% | +2059% | -49% | -22% | -73% | -42% | +35% | +1119% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 51% | +1826% | +51% | 14% | -51% | -23% | +83% | +23% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 39% | +1738% | +320% | 49% | -61% | -9% | +353% | +112% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 13 | 55% | +1668% | +221% | 41% | -70% | -18% | +144% | +19% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 10 | 53% | +1626% | +80% | 21% | -77% | -20% | +74% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 52% | +1578% | +182% | 37% | -51% | -14% | +104% | +19% |
| ODFL | 2012-03-06 → 2023-05-09 | 11.2 | 3 | 27% | +1516% | +109% | 27% | -38% | -6% | +136% | +311% |
| NOVO-B.CO | 2010-12-30 → 2024-09-24 | 13.7 | 3 | 14% | +1367% | +44% | 13% | -46% | -6% | +58% | +284% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 50% | +1303% | +441% | 64% | -58% | -16% | +140% | +23% |
| HEI | 2011-12-02 → 2024-12-24 | 13.1 | 4 | 11% | +1250% | +9% | 3% | -58% | -9% | +23% | +83% |
| SHOP.TO | 2017-10-20 → 2026-01-30 | 8.3 | 5 | 57% | +1181% | +669% | 80% | -85% | -23% | +527% | +22% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 58% | +1178% | +89% | 25% | -48% | -23% | +54% | +28% |
| 0700.HK | 2012-09-25 → 2021-04-26 | 8.6 | 8 | 58% | +1153% | +319% | 57% | -47% | -10% | +81% | +17% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 17% | +1130% | +4% | 2% | -56% | -13% | +14% | +237% |
| XYZ | 2016-12-13 → 2021-12-16 | 5.0 | 5 | 74% | +1079% | +192% | 43% | -62% | -45% | +317% | +30% |
| GOOGL | 2009-08-06 → 2022-01-24 | 12.5 | 9 | 49% | +1061% | +128% | 34% | -31% | -15% | +74% | +15% |
| TDG | 2008-01-03 → 2016-12-14 | 8.9 | 5 | 74% | +936% | +600% | 83% | -47% | -10% | +227% | +14% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +307% | 60% | -68% | -5% | +68% | +38% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 21, 2009: 29, 2010: 28, 2011: 31, 2012: 39, 2013: 29, 2014: 37, 2015: 45, 2016: 35, 2017: 30, 2018: 33, 2019: 36, 2020: 34, 2021: 48, 2022: 45, 2023: 35, 2024: 47, 2025: 49, 2026: 44. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| TDG | 2008-11-30 | 2025-09-30 | 96 | 2008, 2009, 2010, 2012, 2013, 2015, 2016, 2019, 2020, 2024, 2025 |
| AXON | 2013-09-30 | 2026-05-31 | 87 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| AMZN | 2008-11-30 | 2021-09-30 | 86 | 2008, 2009, 2010, 2011, 2012, 2016, 2017, 2018, 2019, 2021 |
| BKNG | 2008-11-30 | 2025-09-30 | 81 | 2008, 2009, 2010, 2011, 2012, 2014, 2015, 2024, 2025 |
| MELI | 2010-08-31 | 2024-11-29 | 81 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| SHOP.TO | 2017-08-31 | 2026-07-31 | 79 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| ANET | 2017-07-31 | 2026-12-31 | 75 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| NFLX | 2009-10-30 | 2019-10-31 | 73 | 2009, 2010, 2011, 2013, 2014, 2016, 2017, 2018, 2019 |
| NVDA | 2017-04-30 | 2026-05-31 | 72 | 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026 |
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| AVGO | 2014-11-30 | 2026-12-31 | 71 | 2014, 2015, 2016, 2017, 2018, 2023, 2024, 2025, 2026 |
| FTNT | 2012-02-29 | 2023-03-31 | 69 | 2012, 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| MPWR | 2008-11-30 | 2022-10-31 | 68 | 2008, 2009, 2014, 2015, 2016, 2017, 2018, 2020, 2021, 2022 |
| NOW | 2014-12-31 | 2025-07-31 | 66 | 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| CPRT | 2008-11-30 | 2024-10-31 | 66 | 2008, 2009, 2017, 2018, 2019, 2020, 2021, 2024 |
| ULTA | 2010-05-31 | 2023-07-31 | 66 | 2010, 2011, 2012, 2013, 2016, 2017, 2022, 2023 |
| REGN | 2011-07-31 | 2023-10-31 | 64 | 2011, 2012, 2013, 2014, 2015, 2016, 2023 |
| GMAB.CO | 2014-01-31 | 2021-11-30 | 62 | 2014, 2015, 2016, 2017, 2020, 2021 |
| VEEV | 2017-03-31 | 2021-11-30 | 57 | 2017, 2018, 2019, 2020, 2021 |
| ISRG | 2008-11-30 | 2025-09-30 | 56 | 2008, 2009, 2010, 2011, 2012, 2013, 2017, 2018, 2019, 2024, 2025 |
| PANW | 2015-05-31 | 2025-05-30 | 54 | 2015, 2016, 2022, 2023, 2024, 2025 |
| META | 2014-09-30 | 2025-11-30 | 52 | 2014, 2015, 2016, 2017, 2024, 2025 |
| NVMI.TA | 2017-12-31 | 2026-08-31 | 50 | 2017, 2018, 2021, 2022, 2025, 2026 |
| 0700.HK | 2014-01-31 | 2021-08-31 | 50 | 2014, 2015, 2017, 2018, 2021 |
| ADBE | 2016-09-30 | 2021-08-31 | 50 | 2016, 2017, 2018, 2019, 2020, 2021 |
| HEI | 2011-08-31 | 2023-09-29 | 49 | 2011, 2012, 2017, 2018, 2019, 2020, 2023 |
| TEAM | 2018-06-29 | 2022-05-31 | 48 | 2018, 2019, 2020, 2021, 2022 |
| FIX | 2019-04-30 | 2026-12-31 | 47 | 2019, 2023, 2024, 2025, 2026 |
| AAPL | 2008-11-30 | 2016-02-29 | 47 | 2008, 2009, 2010, 2011, 2012, 2013, 2015, 2016 |
| TSCO | 2010-01-31 | 2023-07-31 | 46 | 2010, 2011, 2012, 2013, 2021, 2022, 2023 |
| GILD | 2008-11-30 | 2015-12-31 | 46 | 2008, 2009, 2013, 2014, 2015 |
| NOVO-B.CO | 2011-06-30 | 2024-12-31 | 46 | 2011, 2012, 2013, 2023, 2024 |
| URI | 2013-07-31 | 2025-05-30 | 45 | 2013, 2014, 2015, 2023, 2024, 2025 |
| NTRA | 2021-01-31 | 2026-12-31 | 45 | 2021, 2022, 2024, 2025, 2026 |
| ILMN | 2008-11-30 | 2019-09-30 | 45 | 2008, 2009, 2014, 2015, 2019 |
| TSLA | 2013-12-31 | 2022-10-31 | 45 | 2013, 2014, 2015, 2020, 2021, 2022 |
| ODFL | 2012-01-31 | 2023-05-31 | 43 | 2012, 2013, 2014, 2015, 2022, 2023 |
| FTAI | 2018-02-28 | 2026-12-31 | 43 | 2018, 2023, 2024, 2025, 2026 |
| MA | 2009-04-30 | 2020-11-30 | 41 | 2009, 2012, 2013, 2019, 2020 |
| MNST | 2011-10-31 | 2026-12-31 | 40 | 2011, 2012, 2013, 2015, 2016, 2026 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 16, 2009: 21, 2010: 16, 2011: 20, 2012: 24, 2013: 18, 2014: 24, 2015: 37, 2016: 24, 2017: 20, 2018: 27, 2019: 25, 2020: 21, 2021: 35, 2022: 32, 2023: 15, 2024: 30, 2025: 36, 2026: 34. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AMZN | 2008-11-30 | 2021-09-30 | 86 | 2008, 2009, 2010, 2011, 2012, 2016, 2017, 2018, 2019, 2021 |
| NFLX | 2009-10-30 | 2019-10-31 | 73 | 2009, 2010, 2011, 2013, 2014, 2016, 2017, 2018, 2019 |
| BKNG | 2008-11-30 | 2025-04-30 | 72 | 2008, 2009, 2010, 2011, 2012, 2014, 2015, 2024, 2025 |
| MELI | 2010-08-31 | 2024-11-29 | 71 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| AXON | 2015-02-27 | 2026-05-31 | 70 | 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| SHOP.TO | 2018-10-31 | 2026-07-31 | 65 | 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2026-12-31 | 58 | 2017, 2018, 2019, 2024, 2025, 2026 |
| NVDA | 2017-07-31 | 2026-05-31 | 57 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| AVGO | 2015-04-30 | 2026-12-31 | 56 | 2015, 2016, 2017, 2018, 2025, 2026 |
| ULTA | 2010-05-31 | 2017-09-29 | 55 | 2010, 2011, 2012, 2013, 2016, 2017 |
| VEEV | 2017-05-31 | 2021-11-30 | 55 | 2017, 2018, 2019, 2020, 2021 |
| NOW | 2018-06-29 | 2025-07-31 | 54 | 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| TDG | 2012-01-31 | 2025-09-30 | 51 | 2012, 2013, 2015, 2016, 2025 |
| MPWR | 2015-06-30 | 2022-10-31 | 48 | 2015, 2016, 2017, 2021, 2022 |
| FIX | 2019-04-30 | 2026-12-31 | 47 | 2019, 2023, 2024, 2025, 2026 |
| AAPL | 2008-11-30 | 2016-02-29 | 47 | 2008, 2009, 2010, 2011, 2012, 2013, 2015, 2016 |
| TSLA | 2013-12-31 | 2022-10-31 | 45 | 2013, 2014, 2015, 2020, 2021, 2022 |
| NTRA | 2021-01-31 | 2026-12-31 | 45 | 2021, 2022, 2024, 2025, 2026 |
| ILMN | 2008-11-30 | 2019-09-30 | 45 | 2008, 2009, 2014, 2015, 2019 |
| FTAI | 2018-02-28 | 2026-12-31 | 43 | 2018, 2023, 2024, 2025, 2026 |
| TEAM | 2018-12-31 | 2022-05-31 | 42 | 2018, 2019, 2020, 2021, 2022 |
| FTNT | 2015-08-31 | 2023-03-31 | 41 | 2015, 2016, 2020, 2021, 2022, 2023 |
| REGN | 2012-12-31 | 2016-04-29 | 41 | 2012, 2013, 2014, 2015, 2016 |
| ISRG | 2008-11-30 | 2025-09-30 | 40 | 2008, 2009, 2010, 2011, 2012, 2013, 2018, 2019, 2024, 2025 |
| CPRT | 2009-02-27 | 2020-10-30 | 38 | 2009, 2017, 2018, 2019, 2020 |
| TWLO | 2019-03-31 | 2022-02-28 | 36 | 2019, 2020, 2021, 2022 |
| PWR | 2023-04-30 | 2026-12-31 | 36 | 2023, 2024, 2025, 2026 |
| UTHR | 2008-11-30 | 2016-03-31 | 36 | 2008, 2009, 2010, 2014, 2015, 2016 |
| 0700.HK | 2015-04-30 | 2021-08-31 | 35 | 2015, 2017, 2018, 2021 |
| GMAB.CO | 2015-01-30 | 2021-09-30 | 34 | 2015, 2016, 2017, 2020, 2021 |
| CMG | 2010-09-30 | 2015-06-30 | 32 | 2010, 2011, 2012, 2014, 2015 |
| HTHT | 2016-11-30 | 2019-06-30 | 32 | 2016, 2017, 2018, 2019 |
| CNC | 2012-04-30 | 2016-10-31 | 31 | 2012, 2014, 2015, 2016 |
| PLTR | 2024-06-30 | 2026-12-31 | 31 | 2024, 2025, 2026 |
| ADBE | 2018-05-31 | 2021-07-30 | 29 | 2018, 2019, 2020, 2021 |
| PANW | 2015-11-30 | 2025-03-31 | 29 | 2015, 2016, 2022, 2023, 2024, 2025 |
| SMCI | 2011-04-29 | 2025-03-31 | 29 | 2011, 2015, 2024, 2025 |
| INCY | 2014-03-31 | 2016-07-31 | 29 | 2014, 2015, 2016 |
| MTZ | 2009-11-30 | 2026-11-30 | 29 | 2009, 2010, 2012, 2013, 2014, 2018, 2026 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 9, 2009: 15, 2010: 15, 2011: 16, 2012: 18, 2013: 15, 2014: 20, 2015: 20, 2016: 18, 2017: 18, 2018: 23, 2019: 11, 2020: 16, 2021: 16, 2022: 18, 2023: 15, 2024: 19, 2025: 20, 2026: 20. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NFLX | 2009-10-30 | 2019-04-30 | 60 | 2009, 2010, 2011, 2013, 2014, 2016, 2017, 2018, 2019 |
| DXCM | 2014-01-31 | 2020-12-31 | 52 | 2014, 2015, 2016, 2019, 2020 |
| BKNG | 2008-11-30 | 2014-05-30 | 47 | 2008, 2009, 2010, 2011, 2012, 2014 |
| ULTA | 2010-05-31 | 2017-05-31 | 47 | 2010, 2011, 2012, 2013, 2016, 2017 |
| AMZN | 2009-01-30 | 2018-10-31 | 40 | 2009, 2010, 2011, 2016, 2017, 2018 |
| FIX | 2023-03-31 | 2026-12-31 | 39 | 2023, 2024, 2025, 2026 |
| NVDA | 2017-07-31 | 2025-08-31 | 39 | 2017, 2018, 2021, 2022, 2024, 2025 |
| MELI | 2010-08-31 | 2021-02-28 | 36 | 2010, 2011, 2017, 2018, 2020, 2021 |
| TSLA | 2013-12-31 | 2022-10-31 | 35 | 2013, 2014, 2020, 2021, 2022 |
| SHOP.TO | 2018-10-31 | 2025-12-31 | 34 | 2018, 2019, 2020, 2021, 2025 |
| VEEV | 2017-05-31 | 2020-10-30 | 34 | 2017, 2018, 2019, 2020 |
| ILMN | 2008-11-30 | 2015-07-31 | 31 | 2008, 2009, 2014, 2015 |
| AXON | 2015-02-27 | 2025-06-30 | 29 | 2015, 2018, 2019, 2023, 2024, 2025 |
| AVGO | 2015-04-30 | 2025-11-30 | 29 | 2015, 2016, 2017, 2025 |
| TWLO | 2019-03-31 | 2021-07-30 | 27 | 2019, 2020, 2021 |
| AAPL | 2008-11-30 | 2015-10-30 | 27 | 2008, 2010, 2011, 2012, 2015 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| INCY | 2014-03-31 | 2016-05-31 | 25 | 2014, 2015, 2016 |
| MPWR | 2015-09-30 | 2022-10-31 | 25 | 2015, 2016, 2017, 2021, 2022 |
| NOW | 2018-08-31 | 2020-10-30 | 25 | 2018, 2019, 2020 |
| ANET | 2017-08-31 | 2026-12-31 | 25 | 2017, 2018, 2024, 2025, 2026 |
| TDG | 2012-01-31 | 2016-10-31 | 24 | 2012, 2013, 2016 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| ESLT.TA | 2008-11-30 | 2023-07-31 | 23 | 2008, 2009, 2010, 2022, 2023 |
| FTAI | 2023-12-31 | 2026-02-27 | 23 | 2023, 2024, 2025, 2026 |
| REGN | 2012-12-31 | 2016-01-31 | 23 | 2012, 2013, 2014, 2015, 2016 |
| CMG | 2010-09-30 | 2012-06-29 | 22 | 2010, 2011, 2012 |
| UTHR | 2008-11-30 | 2015-03-31 | 21 | 2008, 2009, 2010, 2014, 2015 |
| NTRA | 2021-01-31 | 2026-10-30 | 21 | 2021, 2024, 2025, 2026 |
| TEAM | 2018-12-31 | 2020-07-31 | 20 | 2018, 2019, 2020 |
| FTNT | 2015-08-31 | 2023-03-31 | 20 | 2015, 2021, 2022, 2023 |
| CNC | 2012-05-31 | 2016-06-30 | 19 | 2012, 2014, 2015, 2016 |
| CRDO | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| MNST | 2011-10-31 | 2016-04-29 | 19 | 2011, 2012, 2015, 2016 |
| RKLB | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| TFII.TO | 2012-07-31 | 2023-03-31 | 19 | 2012, 2013, 2022, 2023 |
| PANW | 2015-11-30 | 2023-04-30 | 19 | 2015, 2016, 2022, 2023 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| DLTR | 2010-01-31 | 2012-07-31 | 16 | 2010, 2011, 2012 |
| ODFL | 2013-02-28 | 2023-05-31 | 16 | 2013, 2014, 2022, 2023 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 9, 2009: 15, 2010: 15, 2011: 16, 2012: 18, 2013: 15, 2014: 20, 2015: 20, 2016: 18, 2017: 18, 2018: 23, 2019: 11, 2020: 16, 2021: 16, 2022: 18, 2023: 15, 2024: 19, 2025: 20, 2026: 20. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NFLX | 2009-10-30 | 2019-04-30 | 60 | 2009, 2010, 2011, 2013, 2014, 2016, 2017, 2018, 2019 |
| DXCM | 2014-01-31 | 2020-12-31 | 52 | 2014, 2015, 2016, 2019, 2020 |
| BKNG | 2008-11-30 | 2014-05-30 | 47 | 2008, 2009, 2010, 2011, 2012, 2014 |
| ULTA | 2010-05-31 | 2017-05-31 | 47 | 2010, 2011, 2012, 2013, 2016, 2017 |
| AMZN | 2009-01-30 | 2018-10-31 | 40 | 2009, 2010, 2011, 2016, 2017, 2018 |
| FIX | 2023-03-31 | 2026-12-31 | 39 | 2023, 2024, 2025, 2026 |
| NVDA | 2017-07-31 | 2025-08-31 | 39 | 2017, 2018, 2021, 2022, 2024, 2025 |
| MELI | 2010-08-31 | 2021-02-28 | 36 | 2010, 2011, 2017, 2018, 2020, 2021 |
| TSLA | 2013-12-31 | 2022-10-31 | 35 | 2013, 2014, 2020, 2021, 2022 |
| SHOP.TO | 2018-10-31 | 2025-12-31 | 34 | 2018, 2019, 2020, 2021, 2025 |
| VEEV | 2017-05-31 | 2020-10-30 | 34 | 2017, 2018, 2019, 2020 |
| ILMN | 2008-11-30 | 2015-07-31 | 31 | 2008, 2009, 2014, 2015 |
| AXON | 2015-02-27 | 2025-06-30 | 29 | 2015, 2018, 2019, 2023, 2024, 2025 |
| AVGO | 2015-04-30 | 2025-11-30 | 29 | 2015, 2016, 2017, 2025 |
| TWLO | 2019-03-31 | 2021-07-30 | 27 | 2019, 2020, 2021 |
| AAPL | 2008-11-30 | 2015-10-30 | 27 | 2008, 2010, 2011, 2012, 2015 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| INCY | 2014-03-31 | 2016-05-31 | 25 | 2014, 2015, 2016 |
| MPWR | 2015-09-30 | 2022-10-31 | 25 | 2015, 2016, 2017, 2021, 2022 |
| NOW | 2018-08-31 | 2020-10-30 | 25 | 2018, 2019, 2020 |
| ANET | 2017-08-31 | 2026-12-31 | 25 | 2017, 2018, 2024, 2025, 2026 |
| TDG | 2012-01-31 | 2016-10-31 | 24 | 2012, 2013, 2016 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| ESLT.TA | 2008-11-30 | 2023-07-31 | 23 | 2008, 2009, 2010, 2022, 2023 |
| FTAI | 2023-12-31 | 2026-02-27 | 23 | 2023, 2024, 2025, 2026 |
| REGN | 2012-12-31 | 2016-01-31 | 23 | 2012, 2013, 2014, 2015, 2016 |
| CMG | 2010-09-30 | 2012-06-29 | 22 | 2010, 2011, 2012 |
| UTHR | 2008-11-30 | 2015-03-31 | 21 | 2008, 2009, 2010, 2014, 2015 |
| NTRA | 2021-01-31 | 2026-10-30 | 21 | 2021, 2024, 2025, 2026 |
| TEAM | 2018-12-31 | 2020-07-31 | 20 | 2018, 2019, 2020 |
| FTNT | 2015-08-31 | 2023-03-31 | 20 | 2015, 2021, 2022, 2023 |
| CNC | 2012-05-31 | 2016-06-30 | 19 | 2012, 2014, 2015, 2016 |
| CRDO | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| MNST | 2011-10-31 | 2016-04-29 | 19 | 2011, 2012, 2015, 2016 |
| RKLB | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| TFII.TO | 2012-07-31 | 2023-03-31 | 19 | 2012, 2013, 2022, 2023 |
| PANW | 2015-11-30 | 2023-04-30 | 19 | 2015, 2016, 2022, 2023 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| DLTR | 2010-01-31 | 2012-07-31 | 16 | 2010, 2011, 2012 |
| ODFL | 2013-02-28 | 2023-05-31 | 16 | 2013, 2014, 2022, 2023 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 10, 2009: 22, 2010: 18, 2011: 18, 2012: 19, 2013: 23, 2014: 19, 2015: 18, 2016: 21, 2017: 19, 2018: 21, 2019: 15, 2020: 18, 2021: 21, 2022: 23, 2023: 26, 2024: 20, 2025: 19, 2026: 20. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| ULTA | 2010-05-31 | 2023-03-31 | 51 | 2010, 2011, 2012, 2016, 2017, 2022, 2023 |
| NFLX | 2009-10-30 | 2019-02-28 | 50 | 2009, 2010, 2011, 2013, 2014, 2016, 2018, 2019 |
| SHOP.TO | 2017-08-31 | 2025-12-31 | 47 | 2017, 2018, 2019, 2020, 2021, 2025 |
| DXCM | 2014-01-31 | 2020-12-31 | 44 | 2014, 2015, 2016, 2019, 2020 |
| NVDA | 2017-04-30 | 2025-07-31 | 44 | 2017, 2018, 2021, 2022, 2023, 2024, 2025 |
| BKNG | 2008-11-30 | 2012-04-30 | 41 | 2008, 2009, 2010, 2011, 2012 |
| FIX | 2023-03-31 | 2026-12-31 | 36 | 2023, 2024, 2025, 2026 |
| GMAB.CO | 2014-01-31 | 2017-06-30 | 33 | 2014, 2015, 2016, 2017 |
| TSLA | 2013-12-31 | 2022-06-30 | 33 | 2013, 2014, 2020, 2021, 2022 |
| ANET | 2017-07-31 | 2026-12-31 | 32 | 2017, 2018, 2022, 2023, 2024, 2026 |
| AVGO | 2014-11-30 | 2025-11-30 | 32 | 2014, 2015, 2016, 2017, 2023, 2024, 2025 |
| AXON | 2013-09-30 | 2025-06-30 | 32 | 2013, 2014, 2015, 2018, 2019, 2023, 2024, 2025 |
| REGN | 2011-07-31 | 2015-12-31 | 32 | 2011, 2012, 2013, 2014, 2015 |
| MELI | 2010-08-31 | 2020-11-30 | 29 | 2010, 2011, 2017, 2018, 2019, 2020 |
| TDG | 2008-12-31 | 2020-02-28 | 29 | 2008, 2009, 2010, 2012, 2013, 2019, 2020 |
| VEEV | 2017-03-31 | 2020-10-30 | 28 | 2017, 2018, 2019, 2020 |
| ILMN | 2008-11-30 | 2015-06-30 | 28 | 2008, 2009, 2014, 2015 |
| GILD | 2008-11-30 | 2014-10-31 | 27 | 2008, 2009, 2013, 2014 |
| AMZN | 2009-06-30 | 2018-09-30 | 27 | 2009, 2010, 2011, 2016, 2017, 2018 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| PANW | 2015-05-31 | 2023-08-31 | 25 | 2015, 2016, 2022, 2023 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| MNST | 2011-10-31 | 2016-04-29 | 24 | 2011, 2012, 2015, 2016 |
| TEAM | 2018-07-31 | 2020-05-31 | 23 | 2018, 2019, 2020 |
| TSCO | 2010-01-31 | 2023-02-28 | 22 | 2010, 2011, 2012, 2013, 2023 |
| FTAI | 2023-12-31 | 2026-02-27 | 22 | 2023, 2024, 2025, 2026 |
| CRDO | 2025-02-28 | 2026-11-30 | 22 | 2025, 2026 |
| CMG | 2010-10-31 | 2012-06-29 | 19 | 2010, 2011, 2012 |
| APP | 2024-11-29 | 2026-05-31 | 19 | 2024, 2025, 2026 |
| TWLO | 2019-03-31 | 2021-07-30 | 19 | 2019, 2020, 2021 |
| RKLB | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| INCY | 2014-03-31 | 2016-05-31 | 19 | 2014, 2015, 2016 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| FTNT | 2012-02-29 | 2022-10-31 | 18 | 2012, 2015, 2019, 2022 |
| OKTA | 2019-07-31 | 2020-11-30 | 17 | 2019, 2020 |
| FFIV | 2010-02-28 | 2011-05-31 | 16 | 2010, 2011 |
| VRT | 2024-04-30 | 2026-06-30 | 16 | 2024, 2025, 2026 |
| AAPL | 2008-11-30 | 2012-12-31 | 15 | 2008, 2010, 2011, 2012 |
| ESLT.TA | 2008-11-30 | 2023-06-30 | 15 | 2008, 2009, 2023 |
| META | 2014-09-30 | 2024-10-31 | 14 | 2014, 2015, 2016, 2017, 2024 |

**Stock-level V-shape channel** (the storm rule's credit gate — HY OAS +1.5 points since the index peak, then 5% under its 1-month high — with each stock's own confirmation, stop and exit; a fall of 25%+ from the stock's own peak; one trade per stock per episode). Leverage variants: 1x all; 2x on the list's quality top quartile; 2x all; 3x top quartile; 3x top quartile + 2x rest; stop-sized (3x if the stop is within 5%, else 2x).

Episodes for G15.Q75.G67 (names on the list at entry; returns unlevered, per trade):

| Episode (index peak) | Trades | via third / double bottom | Median fall | Median stop gap | Win rate | Avg return | Median return | Stopped | Exit at peak | Kept on at 1x after | Top-quartile names | Median days |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018-08-29 | 16 | 8 / 8 | 41% | 8.1% | 62% | +15.4% | +19.8% | 6 | 9 | 6 | 1 | 126 |
| 2020-02-19 | 27 | 21 / 6 | 38% | 7.6% | 59% | +18.5% | +20.6% | 11 | 16 | 9 | 8 | 21 |
| 2025-02-19 | 27 | 19 / 8 | 41% | 5.3% | 52% | +20.8% | +20.6% | 13 | 14 | 11 | 8 | 42 |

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
| 2018-08-29 | KKR | 25.21 (2018-07-26) | 17.10 (2018-12-24) | 32% | db | 2019-01-08, 19.35 | 11.5% | 2019-07-24, 25.26 | peak | +30.5% |  | 1x |
| 2018-08-29 | MCHP | 43.78 (2018-06-06) | 26.09 (2018-10-24) | 40% | third | 2019-01-10, 32.77 | 2.4% | 2019-01-14, 31.76 | stop | -3.1% |  | 1x |
| 2018-08-29 | 0700.HK | 53.12 (2018-01-23) | 28.20 (2018-10-30) | 47% | third | 2019-01-10, 36.82 | 0.8% | 2019-01-14, 36.00 | stop | -2.2% |  | 1x |
| 2018-08-29 | P | 26.56 (2018-08-24) | 14.80 (2018-12-24) | 44% | db | 2019-01-18, 17.77 | 13.2% | 2019-06-27, 15.35 | stop | -13.6% |  | 1x |
| 2018-08-29 | CVNA | 12.61 (2018-08-29) | 5.97 (2018-12-21) | 53% | db | 2019-01-24, 7.68 | 21.4% | 2019-04-11, 12.71 | peak | +65.5% |  | 1x |
| 2018-08-29 | 000660.KS | 78.79 (2018-05-23) | 46.13 (2018-12-20) | 41% | db | 2019-01-24, 57.06 | 17.9% | 2020-01-13, 79.97 | peak | +40.1% | yes | 2x |
| 2018-08-29 | COHR | 52.95 (2018-01-19) | 29.58 (2018-12-24) | 44% | db | 2019-01-31, 37.96 | 21.7% | 2019-11-14, 29.25 | stop | -22.9% |  | 1x |
| 2018-08-29 | META | 215.27 (2018-07-25) | 122.79 (2018-12-24) | 43% | third | 2019-02-01, 164.01 | 6.3% | 2020-01-09, 216.06 | peak | +31.7% |  | 1x |
| 2018-08-29 | ANET | 19.29 (2018-08-24) | 11.81 (2018-12-24) | 39% | third | 2019-02-12, 14.90 | 4.0% | 2019-03-21, 19.69 | peak | +32.1% |  | 1x |
| 2020-02-19 | PDD | 43.53 (2019-11-05) | 31.77 (2020-03-18) | 27% | third | 2020-03-25, 37.26 | 4.2% | 2020-03-27, 35.32 | stop | -5.2% |  | 1x |
| 2020-02-19 | SHOP.TO | 54.22 (2020-02-19) | 33.23 (2020-03-16) | 39% | third | 2020-03-25, 43.94 | 8.5% | 2020-04-01, 38.80 | stop | -11.7% |  | 1x |
| 2020-02-19 | AXON | 88.90 (2020-02-19) | 52.61 (2020-03-18) | 41% | third | 2020-03-25, 71.15 | 9.1% | 2020-04-02, 62.64 | stop | -12.0% |  | 1x |
| 2020-02-19 | MDB | 180.09 (2020-02-19) | 98.97 (2020-03-16) | 45% | third | 2020-03-25, 134.30 | 6.2% | 2020-04-02, 125.08 | stop | -6.9% |  | 1x |
| 2020-02-19 | FTNT | 24.27 (2020-02-06) | 15.14 (2020-03-16) | 38% | third | 2020-03-25, 19.39 | 6.2% | 2020-05-07, 27.02 | peak | +39.4% | yes | 2x |
| 2020-02-19 | ZS | 88.21 (2019-07-26) | 39.50 (2020-03-12) | 55% | third | 2020-03-25, 59.13 | 5.7% | 2020-05-29, 98.09 | peak | +65.9% |  | 1x |
| 2020-02-19 | CVNA | 21.36 (2020-02-19) | 5.87 (2020-03-20) | 73% | third | 2020-03-26, 11.31 | 2.5% | 2020-03-27, 9.81 | stop | -13.3% |  | 1x |
| 2020-02-19 | ADSK | 210.76 (2020-02-19) | 136.00 (2020-03-12) | 35% | db | 2020-03-26, 160.88 | 11.8% | 2020-03-27, 141.57 | stop | -12.0% | yes | 2x |
| 2020-02-19 | APO | 43.49 (2020-01-23) | 20.23 (2020-03-23) | 53% | third | 2020-03-26, 32.05 | 12.7% | 2020-04-01, 25.47 | stop | -20.5% | yes | 2x |
| 2020-02-19 | SE | 51.20 (2020-02-19) | 38.00 (2020-03-20) | 26% | third | 2020-03-26, 45.74 | 7.3% | 2020-04-03, 42.10 | stop | -8.0% |  | 1x |
| 2020-02-19 | OKTA | 140.53 (2019-07-26) | 96.08 (2020-03-16) | 32% | third | 2020-03-26, 123.30 | 10.1% | 2020-04-15, 142.47 | peak | +15.5% |  | 1x |
| 2020-02-19 | DXCM | 74.00 (2020-02-18) | 47.79 (2020-03-18) | 35% | third | 2020-03-26, 62.55 | 9.6% | 2020-04-16, 76.57 | peak | +22.4% |  | 1x |
| 2020-02-19 | ADBE | 383.28 (2020-02-19) | 285.00 (2020-03-12) | 26% | db | 2020-03-26, 322.67 | 11.4% | 2020-05-20, 383.63 | peak | +18.9% |  | 1x |
| 2020-02-19 | VEEV | 175.65 (2019-07-11) | 120.93 (2020-03-16) | 31% | third | 2020-03-27, 145.55 | 4.4% | 2020-04-17, 181.12 | peak | +24.4% | yes | 2x |
| 2020-02-19 | GMAB.CO | 242.38 (2020-02-11) | 171.59 (2020-03-16) | 29% | third | 2020-03-31, 203.39 | 4.0% | 2020-05-01, 245.20 | peak | +20.6% | yes | 2x |
| 2020-02-19 | NTRA | 40.40 (2019-11-19) | 17.27 (2020-03-18) | 57% | third | 2020-03-31, 29.86 | 16.3% | 2020-05-07, 43.51 | peak | +45.7% |  | 1x |
| 2020-02-19 | 3690.HK | 14.67 (2020-01-15) | 9.33 (2020-03-19) | 36% | third | 2020-03-31, 12.08 | 8.0% | 2020-05-13, 15.24 | peak | +26.2% |  | 1x |
| 2020-02-19 | GOOGL | 75.47 (2020-02-19) | 52.17 (2020-03-23) | 31% | db | 2020-04-06, 58.56 | 7.6% | 2020-07-10, 76.17 | peak | +30.1% | yes | 2x |
| 2020-02-19 | WDAY | 224.30 (2019-07-11) | 113.87 (2020-03-18) | 49% | db | 2020-04-08, 142.11 | 18.3% | 2020-08-28, 243.88 | peak | +71.6% | yes | 2x |
| 2020-02-19 | FIX | 55.35 (2019-04-16) | 28.96 (2020-03-23) | 48% | db | 2020-04-09, 36.58 | 17.2% | 2020-04-20, 29.82 | stop | -18.5% |  | 1x |
| 2020-02-19 | META | 220.94 (2020-01-29) | 144.51 (2020-03-16) | 35% | third | 2020-04-09, 173.40 | 2.0% | 2020-04-21, 169.05 | stop | -2.5% |  | 1x |
| 2020-02-19 | XYZ | 85.24 (2020-02-19) | 38.09 (2020-03-20) | 55% | third | 2020-04-09, 59.21 | 9.1% | 2020-06-02, 88.00 | peak | +48.6% |  | 1x |
| 2020-02-19 | CRM | 188.73 (2020-02-19) | 121.63 (2020-03-16) | 36% | third | 2020-04-09, 151.23 | 4.8% | 2020-07-06, 193.47 | peak | +27.9% |  | 1x |
| 2020-02-19 | NOW | 71.54 (2020-02-19) | 49.91 (2020-04-03) | 30% | third | 2020-04-15, 59.18 | 3.5% | 2020-05-05, 74.13 | peak | +25.3% | yes | 2x |
| 2020-02-19 | INSM | 33.98 (2020-02-05) | 13.63 (2020-03-23) | 60% | db | 2020-04-17, 19.33 | 27.0% | 2020-09-16, 34.50 | peak | +78.5% |  | 1x |
| 2020-02-19 | P | 23.38 (2019-04-03) | 8.76 (2020-03-18) | 63% | third | 2020-04-27, 14.24 | 4.3% | 2020-05-01, 13.37 | stop | -6.1% |  | 1x |
| 2020-02-19 | FUTU | 17.90 (2019-04-01) | 8.02 (2020-03-23) | 55% | third | 2020-05-11, 11.83 | 4.3% | 2020-06-02, 18.22 | peak | +54.1% |  | 1x |
| 2025-02-19 | CRWD | 113.84 (2025-02-18) | 77.21 (2025-03-10) | 32% | third | 2025-04-11, 94.47 | 5.3% | 2025-05-23, 113.90 | peak | +20.6% |  | 1x |
| 2025-02-19 | NTRA | 177.00 (2025-02-05) | 132.23 (2025-04-08) | 25% | third | 2025-04-14, 148.45 | 0.9% | 2025-04-21, 142.23 | stop | -4.2% |  | 1x |
| 2025-02-19 | PLTR | 124.62 (2025-02-18) | 74.01 (2025-04-04) | 41% | third | 2025-04-15, 98.40 | 7.6% | 2025-04-21, 90.80 | stop | -7.7% | yes | 2x |
| 2025-02-19 | ZS | 242.49 (2024-02-27) | 174.67 (2025-04-04) | 28% | third | 2025-04-15, 204.64 | 3.6% | 2025-04-21, 193.70 | stop | -5.3% | yes | 2x |
| 2025-02-19 | RBLX | 75.47 (2025-02-05) | 51.22 (2025-04-08) | 32% | third | 2025-04-21, 59.91 | 1.0% | 2025-05-13, 77.02 | peak | +28.6% |  | 1x |
| 2025-02-19 | GRAB | 5.67 (2024-11-21) | 3.48 (2025-04-07) | 39% | third | 2025-04-23, 4.38 | 3.9% | 2025-09-12, 6.00 | peak | +37.0% |  | 1x |
| 2025-02-19 | HOOD | 65.28 (2025-02-14) | 34.17 (2025-04-08) | 48% | third | 2025-04-24, 48.15 | 7.5% | 2025-05-27, 66.02 | peak | +37.1% |  | 1x |
| 2025-02-19 | TEAM | 322.94 (2025-02-10) | 183.84 (2025-04-08) | 43% | db | 2025-04-24, 225.08 | 14.3% | 2025-06-20, 189.53 | stop | -15.8% |  | 1x |
| 2025-02-19 | WDAY | 307.21 (2024-02-26) | 210.47 (2025-04-08) | 31% | db | 2025-04-24, 236.87 | 9.6% | 2025-08-11, 213.69 | stop | -9.8% |  | 1x |
| 2025-02-19 | NOW | 234.08 (2025-01-28) | 144.33 (2025-04-04) | 38% | db | 2025-04-24, 187.71 | 19.5% | 2026-01-02, 147.45 | stop | -21.4% |  | 1x |
| 2025-02-19 | SHOP.TO | 129.33 (2025-02-18) | 77.15 (2025-04-08) | 40% | third | 2025-04-25, 97.18 | 2.7% | 2025-05-06, 93.50 | stop | -3.8% |  | 1x |
| 2025-02-19 | ALNY | 300.55 (2024-10-16) | 224.32 (2025-04-08) | 25% | db | 2025-04-25, 251.56 | 10.0% | 2025-05-30, 304.56 | peak | +21.1% |  | 1x |
| 2025-02-19 | NVDA | 148.80 (2025-01-06) | 93.92 (2025-04-04) | 37% | db | 2025-04-25, 110.55 | 12.7% | 2025-06-25, 153.69 | peak | +39.0% | yes | 2x |
| 2025-02-19 | 8411.T | 27.72 (2025-02-19) | 19.38 (2025-04-07) | 30% | third | 2025-04-25, 23.53 | 5.9% | 2025-07-23, 28.88 | peak | +22.7% |  | 1x |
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
| 2025-02-19 | UTHR | 410.00 (2024-11-08) | 278.89 (2025-04-10) | 32% | third | 2025-06-03, 324.20 | 0.5% | 2025-06-05, 319.71 | stop | -1.4% |  | 1x |
| 2025-02-19 | LLY | 945.62 (2024-08-30) | 706.82 (2025-05-23) | 25% | third | 2025-06-11, 800.81 | 1.8% | 2025-06-17, 783.61 | stop | -2.1% | yes | 2x |

## 5. Named compounders: when did the system first flag them?

| Ticker | Obvious from | First month-end in score top quintile | First score top quintile ∩ buy state | Price gain from that flag to the later high |
|---|---:|---|---|---:|
| NVDA | 2016 | 2007-12-31 | 2016-11-30 | +10461% |
| AMD | 2018 | 2010-08-31 | 2018-07-31 | +3443% |
| AVGO | 2016 | 2010-06-30 | 2010-10-31 | +27658% |
| ANET | 2017 | 2015-03-31 | 2015-08-31 | +4921% |
| NFLX | 2015 | 2007-12-31 | 2008-02-29 | +29583% |
| TSLA | 2020 | 2014-02-28 | 2014-02-28 | +2902% |
| SMCI | 2023 | 2008-01-31 | 2010-02-28 | +7815% |
| PLTR | 2024 | 2023-05-31 | 2023-05-31 | +1347% |
| CRDO | 2025 | 2025-03-31 | 2025-06-30 | +227% |
| ALAB | 2025 | 2025-01-31 | 2025-07-31 | +253% |
| MU | 2025 | 2010-07-30 | 2014-01-31 | +5301% |
| SNDK | 2026 | 2026-05-31 | 2026-05-31 | +38% |
| NOW | 2016 | 2015-08-31 | 2015-11-30 | +1245% |
| CRWD | 2020 | 2020-06-30 | 2020-06-30 | +1012% |
| DDOG | 2020 | 2020-07-31 | 2020-09-30 | +187% |
| AXON | 2021 | 2008-02-29 | 2012-11-30 | +10444% |
| FICO | 2021 | 2016-07-31 | 2016-07-31 | +1782% |
| APP | 2024 | 2023-11-30 | 2024-02-29 | +1128% |
| VRT | 2023 | 2023-10-31 | 2023-10-31 | +861% |
| FIX | 2023 | 2008-05-30 | 2008-08-31 | +16242% |
| PWR | 2022 | 2008-02-29 | 2008-08-31 | +2407% |
| CLS.TO | 2024 | 2024-04-30 | 2024-04-30 | +982% |
| SHOP.TO | 2017 | 2016-03-31 | 2018-02-28 | +1191% |
| MELI | 2017 | 2008-08-31 | 2009-08-31 | +8471% |
| LLY | 2023 | 2009-05-31 | 2009-12-31 | +6102% |
| ASML | 2017 | not in universe/prices | | |
| 2330.TW | 2020 | not in universe/prices | | |
| RHM.DE | 2023 | no fundamentals | – |  |
| SAP | 2024 | not in universe/prices | | |
| HOOD | 2025 | 2024-08-30 | 2025-02-28 | +204% |
| CVNA | 2024 | 2018-11-30 | – |  |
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

- FMP symbols requested: 640; with income statements: 635; with ≥ 40 quarters (10y): 567; median first quarter: 1997-01-31; median earnings rows: 120
- Tickers with usable quarters: 635; median quarters per ticker: 120; earliest usable quarter overall: 1985-06-30

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
