# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-02 08:34 UTC · 229 month-ends 2007-12-31 → 2026-12-31 · 1734 tickers with prices · 635 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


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
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +22.4% | -43.5% | 2026-12-15 | 0.99 | 1254 | 36% | +7.3% | -2.6% | 7% | 0% | 49 / 94 | 17.2 | 29 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +22.0% | -42.3% | 2026-12-15 | 1.00 | 1254 | 36% | +7.3% | -2.6% | 7% | 0% | 49 / 94 | 17.2 | 29 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +21.0% | -36.1% | 2026-12-16 | 0.97 | 1103 | 38% | +7.9% | -2.3% | 7% | 0% | 67 / 102 | 16.5 | 29 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.6% | -35.7% | 2026-11-20 | 1.11 | 717 | 44% | +13.3% | -2.2% | 12% | 1% | 100 / 146 | 15.5 | 29 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.4% | -32.5% | 2026-11-20 | 1.13 | 717 | 44% | +13.3% | -2.2% | 12% | 1% | 100 / 146 | 15.5 | 29 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.5% | -29.3% | 2025-04-07 | 1.06 | 648 | 44% | +11.5% | -2.3% | 11% | 0% | 100 / 145 | 14.1 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +26.6% | -33.8% | 2026-11-20 | 1.13 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.3% | -30.9% | 2026-11-20 | 1.16 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +26.2% | -30.3% | 2026-11-20 | 1.15 | 578 | 49% | +17.4% | -0.7% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.7% | -30.2% | 2026-11-06 | 1.06 | 545 | 48% | +14.4% | -1.3% | 12% | 0% | 121 / 170 | 13.8 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +26.7% | -27.8% | 2025-04-07 | 1.22 | 708 | 48% | +16.2% | -1.4% | 14% | 1% | 129 / 181 | 18.9 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +26.3% | -27.8% | 2025-04-07 | 1.21 | 724 | 48% | +16.3% | -1.1% | 13% | 1% | 129 / 181 | 19.3 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +23.7% | -31.0% | 2026-11-20 | 1.10 | 573 | 51% | +29.0% | +0.9% | 17% | 3% | 202 / 327 | 27.6 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +25.2% | -29.9% | 2023-05-02 | 1.12 | 542 | 50% | +24.5% | +0.0% | 17% | 3% | 165 / 282 | 22.5 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +25.4% | -32.8% | 2026-11-20 | 1.10 | 566 | 50% | +20.9% | +0.0% | 15% | 2% | 148 / 219 | 18.3 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +26.3% | -31.6% | 2026-11-20 | 1.15 | 571 | 50% | +21.1% | -0.1% | 16% | 3% | 141 / 213 | 17.9 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +26.0% | -32.0% | 2026-11-20 | 1.14 | 608 | 49% | +20.0% | -0.7% | 14% | 2% | 140 / 206 | 18.5 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.0% | -28.2% | 2026-11-20 | 1.13 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.4% | -32.0% | 2019-10-02 | 1.01 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.4% | -28.2% | 2026-11-20 | 1.08 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +25.1% | -36.6% | 2009-07-08 | 1.06 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +21.1% | -38.6% | 2026-11-20 | 1.04 | 600 | 50% | +11.2% | +0.2% | 10% | 1% | 94 / 149 | 13.2 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +24.5% | -28.1% | 2026-11-20 | 1.12 | 590 | 49% | +14.0% | -0.7% | 13% | 2% | 113 / 170 | 14.8 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +23.7% | -30.6% | 2026-11-20 | 1.07 | 497 | 45% | +14.2% | -2.3% | 12% | 1% | 110 / 166 | 12.2 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +24.6% | -27.5% | 2026-11-20 | 1.13 | 554 | 49% | +16.1% | -0.7% | 13% | 1% | 128 / 181 | 14.8 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +26.8% | -27.6% | 2025-04-07 | 1.19 | 526 | 49% | +17.6% | -0.5% | 14% | 1% | 128 / 183 | 14.2 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +25.6% | -27.4% | 2018-12-24 | 1.15 | 482 | 49% | +17.6% | -0.7% | 14% | 1% | 128 / 183 | 13.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +26.1% | -30.1% | 2026-11-25 | 1.16 | 464 | 50% | +18.3% | +0.2% | 14% | 1% | 129 / 183 | 12.5 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +29.4% | -29.1% | 2026-11-20 | 1.28 | 803 | 49% | +18.6% | -0.6% | 14% | 1% | 118 / 166 | 19.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +29.6% | -29.5% | 2025-04-07 | 1.28 | 803 | 49% | +18.4% | -0.4% | 14% | 1% | 118 / 166 | 19.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; tier: share 25% | basket 12% then under its 50-day | monthly EW | storm | +29.8% | -29.8% | 2026-11-20 | 1.29 | 796 | 50% | +20.0% | -0.2% | 14% | 1% | 123 / 170 | 19.9 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; tier: share 25% | basket 12% then under its 50-day | monthly EW | storm [executed one close later] | +29.9% | -29.6% | 2026-11-20 | 1.29 | 796 | 50% | +20.0% | -0.1% | 14% | 1% | 123 / 170 | 19.9 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; tier: share 25% | basket 15% then under its 50-day | monthly EW | storm | +29.6% | -30.4% | 2026-11-20 | 1.28 | 777 | 51% | +20.8% | +0.3% | 15% | 1% | 128 / 177 | 20.3 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; tier: share 25% | basket 15% then under its 50-day | monthly EW | storm [executed one close later] | +29.7% | -30.1% | 2026-11-20 | 1.28 | 777 | 51% | +20.8% | +0.7% | 15% | 1% | 128 / 177 | 20.3 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +19.5% | -29.0% | 2011-10-03 | 1.00 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +22.1% | -29.0% | 2026-11-20 | 1.08 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +19.1% | -29.0% | 2011-10-03 | 0.98 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +22.4% | -26.8% | 2011-12-19 | 1.12 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +34.7% | -30.9% | 2026-11-20 | 1.27 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +29.1% | -30.9% | 2026-11-20 | 1.18 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +28.5% | -30.9% | 2026-11-20 | 1.19 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +25.6% | -30.9% | 2026-11-20 | 1.14 | 651 | 48% | +16.4% | -0.9% | 13% | 2% | 119 / 171 | 16.2 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +26.4% | -30.9% | 2026-11-20 | 1.16 | 651 | 48% | +16.4% | -0.9% | 13% | 2% | 119 / 171 | 16.2 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +28.9% | -33.8% | 2020-04-03 | 1.20 | 651 | 48% | +16.4% | -0.9% | 13% | 2% | 119 / 171 | 16.2 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +27.2% | -31.8% | 2020-04-03 | 1.18 | 651 | 48% | +16.4% | -0.9% | 13% | 2% | 119 / 171 | 16.2 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +29.7% | -35.0% | 2020-04-03 | 1.21 | 651 | 48% | +16.4% | -0.9% | 13% | 2% | 119 / 171 | 16.2 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +29.7% | -34.7% | 2020-04-03 | 1.22 | 651 | 48% | +16.4% | -0.9% | 13% | 2% | 119 / 171 | 16.2 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +26.4% | -30.9% | 2026-11-20 | 1.16 | 658 | 49% | +16.4% | -0.3% | 13% | 2% | 111 / 164 | 15.8 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +29.0% | -34.0% | 2020-04-03 | 1.21 | 658 | 49% | +16.4% | -0.3% | 13% | 2% | 111 / 164 | 15.8 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +29.4% | -35.2% | 2020-04-03 | 1.21 | 658 | 49% | +16.4% | -0.3% | 13% | 2% | 111 / 164 | 15.8 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +29.8% | -34.9% | 2020-04-03 | 1.22 | 658 | 49% | +16.4% | -0.3% | 13% | 2% | 111 / 164 | 15.8 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +27.7% | -30.9% | 2026-11-20 | 1.16 | 599 | 47% | +16.8% | -1.3% | 14% | 2% | 129 / 182 | 15.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +32.9% | -30.9% | 2026-11-20 | 1.27 | 599 | 47% | +16.8% | -1.3% | 14% | 2% | 129 / 182 | 15.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +31.4% | -30.9% | 2026-11-20 | 1.27 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +29.4% | -30.9% | 2026-11-20 | 1.16 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +32.6% | -30.9% | 2026-11-20 | 1.20 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +25.5% | -30.9% | 2026-11-20 | 1.12 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +28.7% | -30.9% | 2026-11-20 | 1.13 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +30.6% | -30.9% | 2026-11-20 | 1.16 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +29.9% | -30.9% | 2026-11-20 | 1.19 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +35.2% | -30.9% | 2026-11-20 | 1.29 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +38.5% | -30.9% | 2026-11-20 | 1.33 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +30.9% | -30.9% | 2026-11-20 | 1.24 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +34.5% | -30.9% | 2026-11-20 | 1.25 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +36.5% | -30.9% | 2026-11-20 | 1.29 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +28.6% | -30.9% | 2026-11-20 | 1.16 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +32.5% | -30.9% | 2026-11-20 | 1.23 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +34.3% | -30.9% | 2026-11-20 | 1.26 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +35.6% | -30.9% | 2026-11-20 | 1.28 | 578 | 49% | +17.2% | -0.5% | 14% | 2% | 128 / 181 | 15.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm, 2x in V windows | +34.7% | -29.1% | 2026-11-20 | 1.39 | 803 | 49% | +18.6% | -0.6% | 14% | 1% | 118 / 166 | 19.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +39.5% | -29.1% | 2026-11-20 | 1.39 | 803 | 49% | +18.6% | -0.6% | 14% | 1% | 118 / 166 | 19.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed [executed one close later] | +38.8% | -29.5% | 2010-07-02 | 1.37 | 803 | 49% | +18.4% | -0.4% | 14% | 1% | 118 / 166 | 19.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm, 2x in V windows | +34.8% | -29.5% | 2026-11-20 | 1.38 | 789 | 51% | +20.9% | +0.3% | 14% | 1% | 129 / 175 | 20.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +39.6% | -30.4% | 2010-07-02 | 1.38 | 789 | 51% | +20.9% | +0.3% | 14% | 1% | 129 / 175 | 20.4 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm, 2x in V windows | +34.9% | -33.3% | 2026-11-20 | 1.37 | 757 | 50% | +21.2% | +0.2% | 15% | 1% | 137 / 186 | 20.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +39.7% | -33.3% | 2026-11-20 | 1.38 | 757 | 50% | +21.2% | +0.2% | 15% | 1% | 137 / 186 | 20.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm, 2x in V windows | +34.2% | -34.8% | 2026-11-20 | 1.35 | 794 | 49% | +20.5% | -0.4% | 15% | 1% | 132 / 182 | 21.3 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +38.9% | -34.8% | 2026-11-20 | 1.36 | 794 | 49% | +20.5% | -0.4% | 15% | 1% | 132 / 182 | 21.3 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +32.9% | -29.1% | 2026-11-20 | 1.29 | 803 | 49% | +18.6% | -0.6% | 14% | 1% | 118 / 166 | 19.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book [executed one close later] | +32.8% | -29.5% | 2025-04-07 | 1.28 | 803 | 49% | +18.4% | -0.4% | 14% | 1% | 118 / 166 | 19.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +36.6% | -29.1% | 2026-11-20 | 1.35 | 803 | 49% | +18.6% | -0.6% | 14% | 1% | 118 / 166 | 19.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book [executed one close later] | +35.8% | -29.5% | 2010-07-02 | 1.33 | 803 | 49% | +18.4% | -0.4% | 14% | 1% | 118 / 166 | 19.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +38.2% | -29.1% | 2026-11-20 | 1.38 | 803 | 49% | +18.6% | -0.6% | 14% | 1% | 118 / 166 | 19.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book [executed one close later] | +37.4% | -29.5% | 2010-07-02 | 1.36 | 803 | 49% | +18.4% | -0.4% | 14% | 1% | 118 / 166 | 19.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.2% | -29.1% | 2026-11-20 | 1.40 | 803 | 49% | +18.6% | -0.6% | 14% | 1% | 118 / 166 | 19.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +38.6% | -29.5% | 2010-07-02 | 1.38 | 803 | 49% | +18.4% | -0.4% | 14% | 1% | 118 / 166 | 19.7 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; tier: share 25% | basket 12% then under its 50-day | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.5% | -29.8% | 2026-11-20 | 1.40 | 796 | 50% | +20.0% | -0.2% | 14% | 1% | 123 / 170 | 19.9 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; tier: share 25% | basket 15% then under its 50-day | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +39.1% | -30.4% | 2026-11-20 | 1.39 | 777 | 51% | +20.8% | +0.3% | 15% | 1% | 128 / 177 | 20.3 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +26.9% | -35.3% | 2026-11-20 | 1.14 | 681 | 48% | +16.4% | -0.9% | 13% | 2% | 131 / 181 | 18.2 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.3% | -32.3% | 2026-11-20 | 1.16 | 681 | 48% | +16.4% | -0.9% | 13% | 2% | 131 / 181 | 18.2 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +24.3% | -31.1% | 2026-11-23 | 1.12 | 691 | 47% | +14.3% | -1.2% | 12% | 1% | 122 / 167 | 17.0 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +24.4% | -42.9% | 2009-07-08 | 1.03 | 681 | 48% | +16.4% | -0.9% | 13% | 2% | 131 / 181 | 18.2 | 29 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +35.7% | -32.3% | 2026-11-20 | 1.28 | 681 | 48% | +16.4% | -0.9% | 13% | 2% | 131 / 181 | 18.2 | 29 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +23.5% | -35.3% | 2026-11-23 | 1.01 | 564 | 46% | +13.8% | -1.6% | 11% | 1% | 118 / 163 | 13.6 | 29 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +23.2% | -31.2% | 2026-11-23 | 1.02 | 564 | 46% | +13.8% | -1.6% | 11% | 1% | 118 / 163 | 13.6 | 29 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.4% | -29.9% | 2025-04-07 | 1.04 | 531 | 47% | +13.6% | -0.9% | 11% | 1% | 118 / 162 | 12.7 | 29 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +27.6% | -30.5% | 2026-11-20 | 1.16 | 610 | 49% | +19.1% | -0.5% | 14% | 2% | 152 / 198 | 17.9 | 29 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +26.8% | -28.7% | 2025-04-07 | 1.16 | 610 | 49% | +19.1% | -0.5% | 14% | 2% | 152 / 198 | 17.9 | 29 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +25.5% | -29.0% | 2025-04-07 | 1.13 | 622 | 48% | +17.0% | -0.6% | 14% | 1% | 123 / 182 | 16.8 | 29 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.4% | -28.5% | 2018-12-24 | 1.13 | 610 | 49% | +19.1% | -0.5% | 14% | 2% | 152 / 198 | 17.9 | 29 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.7% | -33.4% | 2019-10-02 | 1.01 | 610 | 49% | +19.1% | -0.5% | 14% | 2% | 152 / 198 | 17.9 | 29 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +22.6% | -29.6% | 2018-12-24 | 1.07 | 610 | 49% | +19.1% | -0.5% | 14% | 2% | 152 / 198 | 17.9 | 29 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +25.1% | -45.3% | 2008-10-27 | 1.02 | 610 | 49% | +19.1% | -0.5% | 14% | 2% | 152 / 198 | 17.9 | 29 |
| Ab10.U75.An30 | daily | Caution/Exit | drift | storm | +23.0% | -41.6% | 2026-11-25 | 1.01 | 1006 | 35% | +6.5% | -2.8% | 6% | 0% | 50 / 91 | 13.4 | 23 |
| Ab10.U75.An30 | daily | Caution/Exit | monthly EW | storm | +22.5% | -40.5% | 2026-11-25 | 1.01 | 1006 | 35% | +6.5% | -2.8% | 6% | 0% | 50 / 91 | 13.4 | 23 |
| Ab10.U75.An30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +21.2% | -32.5% | 2026-11-23 | 0.99 | 871 | 38% | +6.9% | -2.5% | 6% | 0% | 70 / 99 | 12.8 | 23 |
| Ab10.U75.An30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +23.7% | -35.5% | 2020-03-12 | 1.04 | 578 | 43% | +10.4% | -2.7% | 10% | 0% | 99 / 137 | 11.7 | 23 |
| Ab10.U75.An30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +23.7% | -35.7% | 2020-03-12 | 1.07 | 578 | 43% | +10.4% | -2.7% | 10% | 0% | 99 / 137 | 11.7 | 23 |
| Ab10.U75.An30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +20.2% | -34.9% | 2020-04-09 | 0.98 | 508 | 42% | +9.1% | -3.2% | 9% | 0% | 99 / 137 | 10.4 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +25.0% | -33.8% | 2020-03-12 | 1.07 | 472 | 48% | +13.8% | -0.9% | 11% | 1% | 121 / 168 | 11.8 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +24.7% | -33.9% | 2020-03-12 | 1.09 | 472 | 48% | +13.8% | -0.9% | 11% | 1% | 121 / 168 | 11.8 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +24.5% | -31.3% | 2020-03-12 | 1.08 | 472 | 48% | +13.8% | -1.4% | 11% | 1% | 121 / 168 | 11.8 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +20.7% | -29.8% | 2025-04-07 | 0.98 | 438 | 45% | +10.6% | -2.5% | 10% | 0% | 112 / 156 | 10.2 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +21.5% | -30.8% | 2020-03-12 | 1.05 | 472 | 48% | +13.8% | -0.9% | 11% | 1% | 121 / 168 | 11.8 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +18.0% | -39.2% | 2020-03-05 | 0.93 | 472 | 48% | +13.8% | -0.9% | 11% | 1% | 121 / 168 | 11.8 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +20.3% | -33.4% | 2020-03-16 | 0.98 | 472 | 48% | +13.8% | -0.9% | 11% | 1% | 121 / 168 | 11.8 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +22.6% | -39.3% | 2020-03-16 | 0.96 | 472 | 48% | +13.8% | -0.9% | 11% | 1% | 121 / 168 | 11.8 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +28.7% | -28.9% | 2025-04-07 | 1.24 | 683 | 49% | +17.1% | -0.8% | 12% | 1% | 112 / 157 | 16.0 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +28.9% | -30.4% | 2025-04-07 | 1.24 | 683 | 48% | +16.6% | -0.7% | 13% | 1% | 112 / 157 | 16.0 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +37.2% | -30.0% | 2023-10-27 | 1.32 | 683 | 49% | +17.1% | -0.8% | 12% | 1% | 112 / 157 | 16.0 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +36.4% | -31.1% | 2023-10-27 | 1.29 | 683 | 48% | +16.6% | -0.7% | 13% | 1% | 112 / 157 | 16.0 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; tier: share 25% | basket 12% then under its 50-day | monthly EW | storm | +28.9% | -28.9% | 2025-04-07 | 1.24 | 675 | 49% | +18.6% | -0.7% | 13% | 1% | 118 / 161 | 16.3 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; tier: share 25% | basket 12% then under its 50-day | monthly EW | storm [executed one close later] | +29.2% | -30.4% | 2025-04-07 | 1.25 | 675 | 49% | +18.5% | -0.5% | 13% | 1% | 118 / 161 | 16.3 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; tier: share 25% | basket 12% then under its 50-day | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +37.6% | -30.3% | 2010-07-02 | 1.32 | 675 | 49% | +18.6% | -0.7% | 13% | 1% | 118 / 161 | 16.3 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; tier: share 25% | basket 15% then under its 50-day | monthly EW | storm | +28.7% | -28.9% | 2025-04-07 | 1.23 | 658 | 50% | +19.4% | -0.3% | 14% | 1% | 121 / 168 | 16.5 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; tier: share 25% | basket 15% then under its 50-day | monthly EW | storm [executed one close later] | +28.9% | -30.4% | 2025-04-07 | 1.23 | 658 | 50% | +19.3% | -0.2% | 13% | 1% | 121 / 168 | 16.5 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; tier: share 25% | basket 15% then under its 50-day | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +36.9% | -33.7% | 2010-07-02 | 1.30 | 658 | 50% | +19.4% | -0.3% | 14% | 1% | 121 / 168 | 16.5 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +25.5% | -30.6% | 2025-04-07 | 1.09 | 557 | 48% | +13.2% | -1.7% | 11% | 1% | 131 / 172 | 14.3 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +25.1% | -28.9% | 2025-04-07 | 1.11 | 557 | 48% | +13.2% | -1.7% | 11% | 1% | 131 / 172 | 14.3 | 23 |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +22.0% | -30.8% | 2025-04-07 | 1.03 | 564 | 46% | +10.9% | -2.0% | 10% | 0% | 119 / 158 | 13.3 | 23 |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +21.2% | -32.3% | 2011-12-19 | 0.92 | 453 | 46% | +10.1% | -2.3% | 9% | 1% | 118 / 154 | 10.3 | 23 |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +21.1% | -31.9% | 2011-12-19 | 0.95 | 453 | 46% | +10.1% | -2.3% | 9% | 1% | 118 / 154 | 10.3 | 23 |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +20.7% | -32.6% | 2011-12-19 | 0.95 | 422 | 47% | +9.7% | -2.4% | 9% | 0% | 117 / 152 | 9.6 | 23 |
| Ab10.U75.An30 | month-end | Caution/Exit | drift | storm | +26.6% | -29.8% | 2025-04-07 | 1.10 | 488 | 49% | +16.5% | -0.5% | 13% | 2% | 152 / 194 | 14.2 | 23 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | storm | +25.8% | -27.8% | 2025-04-07 | 1.10 | 488 | 49% | +16.5% | -0.5% | 13% | 2% | 152 / 194 | 14.2 | 23 |
| Ab10.U75.An30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +23.7% | -29.5% | 2025-04-07 | 1.05 | 499 | 48% | +13.9% | -0.5% | 11% | 1% | 124 / 177 | 13.2 | 23 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | storm + trend half | +22.8% | -26.6% | 2026-11-05 | 1.08 | 488 | 49% | +16.5% | -0.5% | 13% | 2% | 152 / 194 | 14.2 | 23 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.5% | -31.3% | 2019-03-06 | 0.98 | 488 | 49% | +16.5% | -0.5% | 13% | 2% | 152 / 194 | 14.2 | 23 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | trend half | +22.2% | -28.9% | 2023-01-19 | 1.03 | 488 | 49% | +16.5% | -0.5% | 13% | 2% | 152 / 194 | 14.2 | 23 |
| Ab10.U75.An30 | month-end | Caution/Exit | monthly EW | none | +24.4% | -37.3% | 2008-10-27 | 0.99 | 488 | 49% | +16.5% | -0.5% | 13% | 2% | 152 / 194 | 14.2 | 23 |
| Db10.U75.Dn30 | daily | Caution/Exit | drift | storm | +22.4% | -42.1% | 2026-11-25 | 0.98 | 1007 | 35% | +6.1% | -2.9% | 6% | 0% | 49 / 90 | 13.3 | 23 |
| Db10.U75.Dn30 | daily | Caution/Exit | monthly EW | storm | +22.0% | -41.0% | 2026-11-25 | 0.99 | 1007 | 35% | +6.1% | -2.9% | 6% | 0% | 49 / 90 | 13.3 | 23 |
| Db10.U75.Dn30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +20.6% | -33.0% | 2026-11-23 | 0.96 | 872 | 37% | +6.6% | -2.6% | 6% | 0% | 69 / 98 | 12.7 | 23 |
| Db10.U75.Dn30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +22.6% | -35.7% | 2020-03-12 | 1.00 | 578 | 42% | +9.6% | -3.1% | 10% | 0% | 99 / 135 | 11.6 | 23 |
| Db10.U75.Dn30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +22.8% | -35.8% | 2020-03-12 | 1.03 | 578 | 42% | +9.6% | -3.1% | 10% | 0% | 99 / 135 | 11.6 | 23 |
| Db10.U75.Dn30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +19.4% | -35.2% | 2020-04-09 | 0.95 | 506 | 41% | +8.3% | -3.9% | 9% | 0% | 99 / 135 | 10.2 | 23 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +23.7% | -34.8% | 2020-03-12 | 1.02 | 474 | 47% | +12.7% | -1.6% | 11% | 1% | 119 / 164 | 11.6 | 23 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +23.5% | -34.8% | 2020-03-12 | 1.05 | 474 | 47% | +12.7% | -1.6% | 11% | 1% | 119 / 164 | 11.6 | 23 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +23.3% | -32.4% | 2020-03-12 | 1.04 | 474 | 47% | +12.7% | -1.9% | 11% | 1% | 119 / 164 | 11.6 | 23 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +19.6% | -29.9% | 2025-04-07 | 0.94 | 438 | 44% | +9.7% | -2.8% | 10% | 0% | 112 / 154 | 10.1 | 23 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +20.4% | -32.5% | 2020-03-12 | 1.00 | 474 | 47% | +12.7% | -1.6% | 11% | 1% | 119 / 164 | 11.6 | 23 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +17.0% | -40.7% | 2020-03-05 | 0.89 | 474 | 47% | +12.7% | -1.6% | 11% | 1% | 119 / 164 | 11.6 | 23 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +19.1% | -34.7% | 2020-03-16 | 0.93 | 474 | 47% | +12.7% | -1.6% | 11% | 1% | 119 / 164 | 11.6 | 23 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +21.1% | -40.1% | 2020-03-16 | 0.91 | 474 | 47% | +12.7% | -1.6% | 11% | 1% | 119 / 164 | 11.6 | 23 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +27.8% | -29.2% | 2026-11-20 | 1.20 | 684 | 48% | +16.2% | -1.3% | 12% | 1% | 110 / 154 | 15.7 | 23 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +28.0% | -30.4% | 2025-04-07 | 1.21 | 684 | 47% | +15.8% | -1.1% | 13% | 1% | 110 / 154 | 15.7 | 23 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +36.2% | -29.7% | 2010-07-02 | 1.29 | 684 | 48% | +16.2% | -1.3% | 12% | 1% | 110 / 154 | 15.7 | 23 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +35.3% | -30.8% | 2023-10-27 | 1.27 | 684 | 47% | +15.8% | -1.1% | 13% | 1% | 110 / 154 | 15.7 | 23 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; tier: share 25% | basket 12% then under its 50-day | monthly EW | storm | +28.2% | -29.6% | 2026-11-20 | 1.22 | 678 | 48% | +17.8% | -1.1% | 13% | 1% | 114 / 158 | 16.0 | 23 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; tier: share 25% | basket 12% then under its 50-day | monthly EW | storm [executed one close later] | +28.4% | -30.4% | 2025-04-07 | 1.22 | 678 | 48% | +17.7% | -0.7% | 13% | 1% | 114 / 158 | 16.0 | 23 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; tier: share 25% | basket 12% then under its 50-day | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +36.8% | -30.3% | 2010-07-02 | 1.30 | 678 | 48% | +17.8% | -1.1% | 13% | 1% | 114 / 158 | 16.0 | 23 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; tier: share 25% | basket 15% then under its 50-day | monthly EW | storm | +28.0% | -30.4% | 2026-11-20 | 1.21 | 660 | 49% | +18.6% | -0.7% | 14% | 1% | 118 / 165 | 16.3 | 23 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; tier: share 25% | basket 15% then under its 50-day | monthly EW | storm [executed one close later] | +28.1% | -30.6% | 2026-11-20 | 1.20 | 660 | 49% | +18.5% | -0.3% | 13% | 1% | 118 / 165 | 16.3 | 23 |
| Db10.U75.Dn30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; tier: share 25% | basket 15% then under its 50-day | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +36.0% | -33.7% | 2010-07-02 | 1.28 | 660 | 49% | +18.6% | -0.7% | 14% | 1% | 118 / 165 | 16.3 | 23 |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +24.8% | -30.6% | 2025-04-07 | 1.06 | 557 | 47% | +12.6% | -1.8% | 11% | 1% | 129 / 171 | 14.2 | 23 |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +24.4% | -28.9% | 2025-04-07 | 1.08 | 557 | 47% | +12.6% | -1.8% | 11% | 1% | 129 / 171 | 14.2 | 23 |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +21.4% | -30.8% | 2025-04-07 | 1.01 | 562 | 46% | +10.5% | -2.2% | 10% | 0% | 118 / 157 | 13.2 | 23 |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +20.3% | -35.5% | 2011-12-19 | 0.90 | 451 | 46% | +9.6% | -2.4% | 9% | 1% | 118 / 153 | 10.2 | 23 |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +20.4% | -35.0% | 2011-12-19 | 0.92 | 451 | 46% | +9.6% | -2.4% | 9% | 1% | 118 / 153 | 10.2 | 23 |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +20.2% | -32.5% | 2011-12-19 | 0.93 | 421 | 47% | +9.3% | -2.5% | 9% | 0% | 117 / 151 | 9.5 | 23 |
| Db10.U75.Dn30 | month-end | Caution/Exit | drift | storm | +26.5% | -29.4% | 2025-04-07 | 1.10 | 487 | 49% | +16.7% | -0.5% | 13% | 2% | 152 / 195 | 14.2 | 23 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | storm | +25.7% | -27.5% | 2026-11-20 | 1.10 | 487 | 49% | +16.7% | -0.5% | 13% | 2% | 152 / 195 | 14.2 | 23 |
| Db10.U75.Dn30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -28.8% | 2025-04-07 | 1.05 | 497 | 48% | +14.0% | -0.5% | 12% | 1% | 124 / 177 | 13.2 | 23 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend half | +22.7% | -26.6% | 2026-11-05 | 1.08 | 487 | 49% | +16.7% | -0.5% | 13% | 2% | 152 / 195 | 14.2 | 23 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.3% | -31.3% | 2019-03-06 | 0.98 | 487 | 49% | +16.7% | -0.5% | 13% | 2% | 152 / 195 | 14.2 | 23 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | trend half | +22.1% | -28.6% | 2023-01-19 | 1.03 | 487 | 49% | +16.7% | -0.5% | 13% | 2% | 152 / 195 | 14.2 | 23 |
| Db10.U75.Dn30 | month-end | Caution/Exit | monthly EW | none | +24.3% | -38.5% | 2008-10-27 | 0.98 | 487 | 49% | +16.7% | -0.5% | 13% | 2% | 152 / 195 | 14.2 | 23 |
| Ab8.Q75.An30 | daily | Caution/Exit | drift | storm | +23.7% | -43.9% | 2026-11-23 | 1.02 | 959 | 35% | +7.0% | -3.2% | 7% | 0% | 49 / 90 | 12.6 | 22 |
| Ab8.Q75.An30 | daily | Caution/Exit | monthly EW | storm | +23.2% | -42.7% | 2026-11-23 | 1.03 | 959 | 35% | +7.0% | -3.2% | 7% | 0% | 49 / 90 | 12.6 | 22 |
| Ab8.Q75.An30 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +22.4% | -36.4% | 2026-11-23 | 1.02 | 822 | 37% | +7.8% | -2.6% | 7% | 0% | 70 / 99 | 12.0 | 22 |
| Ab8.Q75.An30 | daily, 3-day confirmation | Caution/Exit | drift | storm | +24.8% | -35.4% | 2026-11-20 | 1.07 | 550 | 43% | +12.3% | -2.9% | 12% | 1% | 97 / 136 | 11.0 | 22 |
| Ab8.Q75.An30 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +24.5% | -32.3% | 2026-11-20 | 1.09 | 550 | 43% | +12.3% | -2.9% | 12% | 1% | 97 / 136 | 11.0 | 22 |
| Ab8.Q75.An30 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +20.6% | -29.4% | 2023-05-02 | 0.99 | 481 | 42% | +10.0% | -3.5% | 11% | 0% | 99 / 136 | 9.8 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit | drift | storm | +25.0% | -33.3% | 2026-11-20 | 1.07 | 450 | 47% | +15.2% | -1.7% | 13% | 2% | 126 / 166 | 11.0 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +24.8% | -30.3% | 2026-11-20 | 1.09 | 450 | 47% | +15.2% | -1.7% | 13% | 2% | 126 / 166 | 11.0 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +24.9% | -30.0% | 2026-11-20 | 1.09 | 450 | 47% | +15.3% | -1.9% | 13% | 2% | 126 / 166 | 11.0 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +19.6% | -36.8% | 2026-11-06 | 0.94 | 415 | 44% | +11.7% | -2.9% | 11% | 0% | 118 / 154 | 9.5 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +21.8% | -28.0% | 2023-02-21 | 1.06 | 450 | 47% | +15.2% | -1.7% | 13% | 2% | 126 / 166 | 11.0 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +18.7% | -33.1% | 2019-10-02 | 0.96 | 450 | 47% | +15.2% | -1.7% | 13% | 2% | 126 / 166 | 11.0 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.0% | -28.5% | 2018-12-24 | 1.00 | 450 | 47% | +15.2% | -1.7% | 13% | 2% | 126 / 166 | 11.0 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +23.0% | -38.1% | 2009-07-10 | 0.98 | 450 | 47% | +15.2% | -1.7% | 13% | 2% | 126 / 166 | 11.0 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +28.7% | -28.2% | 2026-11-20 | 1.24 | 669 | 49% | +18.2% | -0.7% | 14% | 1% | 112 / 157 | 15.5 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +29.2% | -28.8% | 2025-04-07 | 1.26 | 669 | 49% | +17.9% | -0.4% | 14% | 1% | 112 / 157 | 15.5 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +36.6% | -28.4% | 2023-10-26 | 1.33 | 669 | 49% | +18.2% | -0.7% | 14% | 1% | 112 / 157 | 15.5 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +36.9% | -28.8% | 2025-04-07 | 1.33 | 669 | 49% | +17.9% | -0.4% | 14% | 1% | 112 / 157 | 15.5 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; tier: share 25% | basket 12% then under its 50-day | monthly EW | storm | +29.2% | -29.7% | 2026-11-20 | 1.26 | 656 | 50% | +20.1% | -0.3% | 15% | 1% | 123 / 163 | 15.8 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; tier: share 25% | basket 12% then under its 50-day | monthly EW | storm [executed one close later] | +29.6% | -29.6% | 2026-11-20 | 1.26 | 656 | 50% | +20.1% | +0.1% | 15% | 1% | 123 / 163 | 15.8 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; tier: share 25% | basket 12% then under its 50-day | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +37.4% | -29.7% | 2026-11-20 | 1.34 | 656 | 50% | +20.1% | -0.3% | 15% | 1% | 123 / 163 | 15.8 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; tier: share 25% | basket 15% then under its 50-day | monthly EW | storm | +28.8% | -30.2% | 2026-11-20 | 1.24 | 638 | 50% | +21.0% | +0.3% | 15% | 1% | 128 / 170 | 16.0 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; tier: share 25% | basket 15% then under its 50-day | monthly EW | storm [executed one close later] | +29.2% | -30.0% | 2026-11-20 | 1.25 | 638 | 51% | +21.0% | +0.8% | 15% | 1% | 128 / 170 | 16.0 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; tier: share 25% | basket 15% then under its 50-day | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +36.5% | -31.0% | 2010-07-02 | 1.31 | 638 | 50% | +21.0% | +0.3% | 15% | 1% | 128 / 170 | 16.0 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +26.3% | -34.1% | 2026-11-20 | 1.10 | 537 | 45% | +14.4% | -2.6% | 13% | 3% | 127 / 168 | 13.3 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +25.8% | -31.2% | 2026-11-20 | 1.12 | 537 | 45% | +14.4% | -2.6% | 13% | 3% | 127 / 168 | 13.3 | 22 |
| Ab8.Q75.An30 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +23.1% | -30.1% | 2026-11-23 | 1.05 | 540 | 44% | +12.1% | -2.8% | 11% | 1% | 118 / 154 | 12.3 | 22 |
| Ab8.Q75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +22.3% | -35.3% | 2026-11-23 | 0.97 | 431 | 44% | +12.6% | -3.2% | 11% | 1% | 113 / 153 | 9.8 | 22 |
| Ab8.Q75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +22.0% | -31.2% | 2026-11-23 | 0.98 | 431 | 44% | +12.6% | -3.2% | 11% | 1% | 113 / 153 | 9.8 | 22 |
| Ab8.Q75.An30 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +22.1% | -31.0% | 2023-05-02 | 1.00 | 398 | 47% | +12.4% | -2.6% | 11% | 1% | 116 / 153 | 9.2 | 22 |
| Ab8.Q75.An30 | month-end | Caution/Exit | drift | storm | +27.7% | -29.9% | 2025-04-07 | 1.14 | 459 | 49% | +18.8% | -0.5% | 14% | 2% | 152 / 192 | 13.2 | 22 |
| Ab8.Q75.An30 | month-end | Caution/Exit | monthly EW | storm | +26.7% | -28.1% | 2025-04-07 | 1.14 | 459 | 49% | +18.8% | -0.5% | 14% | 2% | 152 / 192 | 13.2 | 22 |
| Ab8.Q75.An30 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +25.3% | -28.9% | 2023-05-02 | 1.10 | 471 | 47% | +16.4% | -1.2% | 13% | 1% | 123 / 173 | 12.2 | 22 |
| Ab8.Q75.An30 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.8% | -28.6% | 2018-12-24 | 1.12 | 459 | 49% | +18.8% | -0.5% | 14% | 2% | 152 / 192 | 13.2 | 22 |
| Ab8.Q75.An30 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.6% | -31.9% | 2019-03-06 | 1.02 | 459 | 49% | +18.8% | -0.5% | 14% | 2% | 152 / 192 | 13.2 | 22 |
| Ab8.Q75.An30 | month-end | Caution/Exit | monthly EW | trend half | +23.1% | -29.7% | 2018-12-24 | 1.06 | 459 | 49% | +18.8% | -0.5% | 14% | 2% | 152 / 192 | 13.2 | 22 |
| Ab8.Q75.An30 | month-end | Caution/Exit | monthly EW | none | +25.2% | -43.2% | 2008-10-27 | 1.01 | 459 | 49% | +18.8% | -0.5% | 14% | 2% | 152 / 192 | 13.2 | 22 |
| G15.U75.G67 | daily | Caution/Exit | drift | storm | +24.1% | -39.1% | 2026-11-25 | 1.06 | 1132 | 37% | +7.8% | -2.6% | 7% | 0% | 50 / 96 | 15.9 | 25 |
| G15.U75.G67 | daily | Caution/Exit | monthly EW | storm | +23.5% | -38.3% | 2026-11-25 | 1.06 | 1132 | 37% | +7.8% | -2.6% | 7% | 0% | 50 / 96 | 15.9 | 25 |
| G15.U75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +21.4% | -30.6% | 2018-12-24 | 1.00 | 992 | 39% | +8.2% | -2.3% | 7% | 0% | 69 / 104 | 15.2 | 25 |
| G15.U75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.5% | -36.4% | 2020-03-12 | 1.14 | 649 | 44% | +13.6% | -2.1% | 12% | 0% | 102 / 149 | 14.3 | 25 |
| G15.U75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.4% | -36.3% | 2020-03-12 | 1.18 | 649 | 44% | +13.6% | -2.1% | 12% | 0% | 102 / 149 | 14.3 | 25 |
| G15.U75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.2% | -36.2% | 2020-04-09 | 1.10 | 583 | 44% | +12.4% | -2.1% | 12% | 0% | 102 / 149 | 13.0 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.0% | -34.3% | 2020-03-12 | 1.15 | 538 | 50% | +17.0% | -0.3% | 13% | 1% | 130 / 181 | 14.5 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +26.8% | -34.1% | 2020-03-12 | 1.19 | 538 | 50% | +17.0% | -0.3% | 13% | 1% | 130 / 181 | 14.5 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +26.9% | -31.6% | 2020-03-12 | 1.19 | 538 | 50% | +17.1% | -0.1% | 13% | 1% | 130 / 181 | 14.5 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.6% | -29.6% | 2020-04-09 | 1.11 | 506 | 48% | +14.3% | -1.2% | 12% | 0% | 121 / 171 | 13.0 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.3% | -31.0% | 2020-03-12 | 1.15 | 538 | 50% | +17.0% | -0.3% | 13% | 1% | 130 / 181 | 14.5 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.4% | -38.0% | 2020-03-05 | 1.03 | 538 | 50% | +17.0% | -0.3% | 13% | 1% | 130 / 181 | 14.5 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.6% | -33.7% | 2020-03-16 | 1.10 | 538 | 50% | +17.0% | -0.3% | 13% | 1% | 130 / 181 | 14.5 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +25.5% | -39.6% | 2020-03-16 | 1.08 | 538 | 50% | +17.0% | -0.3% | 13% | 1% | 130 / 181 | 14.5 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.9% | -29.7% | 2026-11-20 | 1.33 | 760 | 50% | +18.8% | -0.3% | 14% | 1% | 117 / 165 | 18.7 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +31.1% | -29.8% | 2025-04-07 | 1.33 | 760 | 49% | +18.3% | -0.3% | 14% | 1% | 117 / 165 | 18.7 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +41.1% | -30.7% | 2023-10-27 | 1.43 | 760 | 50% | +18.8% | -0.3% | 14% | 1% | 117 / 165 | 18.7 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +39.9% | -31.8% | 2023-10-27 | 1.40 | 760 | 49% | +18.3% | -0.3% | 14% | 1% | 117 / 165 | 18.7 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; tier: share 25% | basket 12% then under its 50-day | monthly EW | storm | +30.8% | -30.4% | 2026-11-20 | 1.32 | 752 | 50% | +20.0% | +0.1% | 14% | 1% | 120 / 169 | 18.9 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; tier: share 25% | basket 12% then under its 50-day | monthly EW | storm [executed one close later] | +31.0% | -30.6% | 2026-11-20 | 1.32 | 752 | 50% | +19.8% | -0.0% | 14% | 1% | 120 / 169 | 18.9 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; tier: share 25% | basket 12% then under its 50-day | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +40.8% | -30.7% | 2023-10-27 | 1.42 | 752 | 50% | +20.0% | +0.1% | 14% | 1% | 120 / 169 | 18.9 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; tier: share 25% | basket 15% then under its 50-day | monthly EW | storm | +30.5% | -31.0% | 2026-11-20 | 1.31 | 733 | 50% | +20.7% | +0.3% | 15% | 1% | 125 / 175 | 19.2 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; tier: share 25% | basket 15% then under its 50-day | monthly EW | storm [executed one close later] | +30.9% | -31.0% | 2026-11-20 | 1.32 | 733 | 51% | +20.6% | +0.8% | 14% | 1% | 125 / 175 | 19.2 | 25 |
| G15.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed; tier: share 25% | basket 15% then under its 50-day | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +40.4% | -31.0% | 2026-11-20 | 1.41 | 733 | 50% | +20.7% | +0.3% | 15% | 1% | 125 / 175 | 19.2 | 25 |
| G15.U75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.6% | -30.5% | 2025-04-07 | 1.17 | 627 | 49% | +16.6% | -0.8% | 13% | 1% | 135 / 184 | 17.2 | 25 |
| G15.U75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.9% | -28.8% | 2025-04-07 | 1.19 | 627 | 49% | +16.6% | -0.8% | 13% | 1% | 135 / 184 | 17.2 | 25 |
| G15.U75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +24.1% | -30.8% | 2025-04-07 | 1.12 | 634 | 48% | +14.2% | -1.0% | 12% | 0% | 123 / 171 | 16.1 | 25 |
| G15.U75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.3% | -31.1% | 2020-04-09 | 1.03 | 519 | 47% | +13.6% | -1.5% | 11% | 1% | 118 / 166 | 12.6 | 25 |
| G15.U75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +23.8% | -30.9% | 2020-04-09 | 1.05 | 519 | 47% | +13.6% | -1.5% | 11% | 1% | 118 / 166 | 12.6 | 25 |
| G15.U75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.2% | -32.4% | 2011-11-25 | 1.05 | 488 | 48% | +13.0% | -0.8% | 11% | 0% | 118 / 164 | 11.8 | 25 |
| G15.U75.G67 | month-end | Caution/Exit | drift | storm | +27.9% | -29.7% | 2025-04-07 | 1.16 | 560 | 49% | +19.2% | -0.5% | 15% | 1% | 152 / 202 | 16.7 | 25 |
| G15.U75.G67 | month-end | Caution/Exit | monthly EW | storm | +27.1% | -27.8% | 2025-04-07 | 1.17 | 560 | 49% | +19.2% | -0.5% | 15% | 1% | 152 / 202 | 16.7 | 25 |
| G15.U75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +24.8% | -29.5% | 2025-04-07 | 1.10 | 568 | 49% | +16.3% | -0.5% | 14% | 1% | 148 / 186 | 15.7 | 25 |
| G15.U75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.7% | -27.8% | 2018-12-24 | 1.14 | 560 | 49% | +19.2% | -0.5% | 15% | 1% | 152 / 202 | 16.7 | 25 |
| G15.U75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.0% | -32.8% | 2019-03-06 | 1.03 | 560 | 49% | +19.2% | -0.5% | 15% | 1% | 152 / 202 | 16.7 | 25 |
| G15.U75.G67 | month-end | Caution/Exit | monthly EW | trend half | +23.1% | -28.8% | 2018-12-24 | 1.09 | 560 | 49% | +19.2% | -0.5% | 15% | 1% | 152 / 202 | 16.7 | 25 |
| G15.U75.G67 | month-end | Caution/Exit | monthly EW | none | +25.7% | -38.3% | 2008-10-27 | 1.04 | 560 | 49% | +19.2% | -0.5% | 15% | 1% | 152 / 202 | 16.7 | 25 |
| S&P 500 | | | | | +8.7% | -53.9% | 2009-03-09 | 0.52 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Ab10.U75.An30 | Db10.U75.Dn30 | Ab8.Q75.An30 | G15.U75.G67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -1.5% | -1.5% | -1.5% | -1.5% | -1.5% | -38.5% |
| 2009 | +34.9% | +25.8% | +27.4% | +16.5% | +41.0% | +23.5% |
| 2010 | +50.2% | +51.8% | +51.8% | +33.8% | +59.8% | +12.8% |
| 2011 | +4.8% | -2.4% | -2.4% | -1.7% | +2.2% | -0.0% |
| 2012 | +13.0% | +6.3% | +6.3% | +2.1% | +17.4% | +13.4% |
| 2013 | +54.2% | +54.7% | +54.7% | +63.4% | +54.2% | +29.6% |
| 2014 | +17.3% | +17.5% | +17.5% | +22.2% | +14.8% | +11.4% |
| 2015 | +15.6% | +17.3% | +17.3% | +19.2% | +15.5% | -0.7% |
| 2016 | +11.7% | +8.1% | -0.0% | +6.2% | +10.9% | +9.5% |
| 2017 | +63.4% | +59.8% | +54.8% | +77.1% | +57.5% | +19.4% |
| 2018 | +18.9% | +25.1% | +27.0% | +22.3% | +22.4% | -6.2% |
| 2019 | +31.6% | +12.3% | +11.5% | +35.6% | +16.6% | +28.9% |
| 2020 | +102.5% | +64.5% | +60.6% | +117.9% | +60.1% | +16.3% |
| 2021 | +32.4% | +52.5% | +53.0% | +26.1% | +55.8% | +26.9% |
| 2022 | -15.5% | -14.4% | -14.4% | -15.4% | -14.5% | -19.4% |
| 2023 | +38.4% | +47.9% | +46.9% | +44.1% | +50.7% | +24.2% |
| 2024 | +37.9% | +46.9% | +45.4% | +36.6% | +44.0% | +23.3% |
| 2025 | +25.5% | +21.2% | +22.3% | +19.7% | +33.4% | +16.4% |
| 2026 | +9.9% | +16.2% | +8.7% | +6.8% | +9.1% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Ab10.U75.An30 | Db10.U75.Dn30 | Ab8.Q75.An30 | G15.U75.G67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -5.5% | -5.6% | -5.7% | -4.5% | -6.5% | -38.5% |
| 2009 | +39.0% | +27.9% | +27.9% | +29.7% | +42.8% | +23.5% |
| 2010 | +50.7% | +49.3% | +49.3% | +50.2% | +51.4% | +12.8% |
| 2011 | +9.7% | +1.1% | +0.3% | +11.3% | +5.3% | -0.0% |
| 2012 | +17.0% | +16.1% | +16.1% | +5.6% | +20.9% | +13.4% |
| 2013 | +52.6% | +65.8% | +65.8% | +53.2% | +62.3% | +29.6% |
| 2014 | +20.9% | +18.9% | +18.9% | +21.5% | +20.6% | +11.4% |
| 2015 | +18.1% | +13.4% | +13.4% | +21.6% | +13.4% | -0.7% |
| 2016 | +7.7% | +2.8% | +2.8% | +3.4% | +2.2% | +9.5% |
| 2017 | +56.2% | +52.7% | +52.7% | +65.8% | +50.5% | +19.4% |
| 2018 | +15.6% | +26.4% | +26.1% | +20.4% | +18.6% | -6.2% |
| 2019 | +40.3% | +31.8% | +28.1% | +48.9% | +37.8% | +28.9% |
| 2020 | +93.5% | +83.9% | +84.5% | +101.2% | +77.3% | +16.3% |
| 2021 | +28.5% | +35.6% | +36.1% | +27.4% | +36.8% | +26.9% |
| 2022 | -15.3% | -14.6% | -14.6% | -15.6% | -14.2% | -19.4% |
| 2023 | +37.3% | +52.1% | +50.2% | +42.6% | +48.8% | +24.2% |
| 2024 | +49.0% | +44.0% | +44.0% | +55.1% | +46.1% | +23.3% |
| 2025 | +24.5% | +22.8% | +22.8% | +19.4% | +28.0% | +16.4% |
| 2026 | +12.8% | +9.7% | +14.3% | +4.0% | +15.0% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | Ab10.U75.An30 | Db10.U75.Dn30 | Ab8.Q75.An30 | G15.U75.G67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -1.5% | -1.5% | -1.5% | -1.5% | -1.5% | -38.5% |
| 2009 | +34.8% | +26.6% | +28.2% | +16.8% | +40.5% | +23.5% |
| 2010 | +50.9% | +49.4% | +49.4% | +33.8% | +59.6% | +12.8% |
| 2011 | +5.8% | -3.3% | -3.3% | -1.6% | +2.0% | -0.0% |
| 2012 | +12.8% | +6.4% | +6.4% | +2.1% | +17.2% | +13.4% |
| 2013 | +54.7% | +55.5% | +55.5% | +64.2% | +54.9% | +29.6% |
| 2014 | +22.5% | +23.6% | +23.6% | +25.8% | +20.5% | +11.4% |
| 2015 | +14.7% | +15.8% | +15.8% | +18.4% | +14.1% | -0.7% |
| 2016 | +10.9% | +8.0% | -0.2% | +6.1% | +10.1% | +9.5% |
| 2017 | +65.4% | +63.1% | +55.5% | +78.2% | +59.4% | +19.4% |
| 2018 | +18.7% | +25.2% | +28.0% | +22.4% | +21.6% | -6.2% |
| 2019 | +31.6% | +12.3% | +11.6% | +35.6% | +16.4% | +28.9% |
| 2020 | +110.2% | +70.4% | +66.0% | +126.0% | +64.8% | +16.3% |
| 2021 | +33.3% | +52.6% | +54.6% | +28.1% | +55.5% | +26.9% |
| 2022 | -16.0% | -14.6% | -14.6% | -15.7% | -14.9% | -19.4% |
| 2023 | +37.0% | +47.7% | +46.6% | +42.6% | +55.4% | +24.2% |
| 2024 | +36.5% | +43.1% | +41.8% | +35.5% | +39.9% | +23.3% |
| 2025 | +23.7% | +19.5% | +20.7% | +17.5% | +31.8% | +16.4% |
| 2026 | +8.6% | +16.2% | +8.0% | +6.3% | +6.9% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | -1.2% | +43.7% | +135.0% | +36.4% | +59.1% |  | +54.6% |
| G15.Q75.G67 | daily | monthly EW | storm | -0.8% | +45.5% | +132.0% | +38.4% | +56.8% |  | +54.4% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +26.8% | +37.9% | +154.1% | +40.3% | +58.4% |  | +63.5% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +27.2% | +38.9% | +148.7% | +40.4% | +56.9% |  | +62.4% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +25.8% | +41.8% | +155.5% | +38.2% | +57.9% |  | +63.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +25.7% | +41.9% | +147.3% | +39.6% | +56.8% |  | +62.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +22.4% | +40.2% | +145.2% | +41.2% | +53.3% |  | +60.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +25.7% | +60.5% | +137.8% | +37.0% | +56.4% |  | +63.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +25.7% | +58.6% | +138.3% | +37.0% | +54.9% |  | +62.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +17.2% | +58.8% | +125.4% | +33.4% | +45.7% |  | +56.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +20.5% | +54.4% | +142.7% | +39.5% | +49.7% |  | +61.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +20.5% | +58.3% | +150.1% | +39.5% | +51.8% |  | +64.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +20.5% | +59.6% | +141.6% | +38.9% | +51.5% |  | +62.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +19.6% | +50.7% | +136.4% | +32.2% | +51.1% |  | +58.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +24.9% | +25.0% | +111.2% | +35.4% | +40.7% |  | +47.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +24.1% | +9.8% | +79.6% | +31.2% | +25.6% |  | +34.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +25.2% | +28.9% | +116.3% | +33.5% | +44.7% |  | +49.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +26.2% | +50.6% | +158.8% | +44.9% | +65.6% |  | +69.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +26.8% | +15.1% | +86.9% | +30.7% | +32.3% |  | +38.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +29.3% | +22.0% | +109.3% | +39.9% | +29.3% |  | +46.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +27.6% | +15.1% | +80.9% | +28.5% | +32.3% |  | +36.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +25.7% | +19.8% | +107.2% | +30.0% | +26.2% |  | +41.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +54.8% | +74.7% | +242.9% | +51.3% | +97.1% |  | +104.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +47.2% | +50.6% | +154.4% | +31.3% | +71.7% |  | +71.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +49.0% | +52.3% | +154.4% | +36.2% | +58.8% |  | +70.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +25.7% | +45.2% | +123.6% | +39.6% | +55.3% |  | +57.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +25.7% | +48.1% | +140.0% | +39.6% | +59.4% |  | +62.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +25.7% | +63.6% | +168.4% | +39.6% | +87.4% |  | +76.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +25.7% | +50.6% | +157.4% | +39.6% | +63.3% |  | +67.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +25.7% | +66.4% | +187.0% | +39.6% | +91.7% |  | +82.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +25.7% | +67.0% | +182.0% | +39.6% | +96.2% |  | +82.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +25.7% | +55.5% | +141.5% | +39.6% | +49.9% |  | +62.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +25.7% | +81.4% | +170.0% | +39.6% | +69.7% |  | +77.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +25.7% | +82.4% | +186.2% | +39.6% | +69.1% |  | +80.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +25.7% | +84.6% | +183.8% | +39.6% | +77.3% |  | +82.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +45.1% | +41.9% | +147.3% | +36.5% | +56.8% |  | +65.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +45.1% | +74.7% | +242.9% | +36.5% | +97.1% |  | +99.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +25.7% | +74.7% | +242.9% | +39.6% | +97.1% |  | +96.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +54.8% | +41.9% | +147.3% | +51.3% | +56.8% |  | +70.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +54.8% | +41.9% | +147.3% | +84.1% | +56.8% |  | +76.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +13.2% | +41.9% | +147.3% | +38.8% | +56.8% |  | +59.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +54.8% | +41.9% | +147.3% | +51.3% | +56.8% |  | +70.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +54.8% | +41.9% | +147.3% | +79.8% | +56.8% |  | +76.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +54.4% | +41.9% | +147.3% | +61.8% | +56.8% |  | +72.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +54.4% | +74.7% | +242.9% | +61.8% | +97.1% |  | +106.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +54.4% | +74.7% | +242.9% | +96.8% | +97.1% |  | +113.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +12.9% | +74.7% | +242.9% | +43.2% | +97.1% |  | +94.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +54.4% | +74.7% | +242.9% | +61.8% | +97.1% |  | +106.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +54.4% | +74.7% | +242.9% | +92.3% | +97.1% |  | +112.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +36.4% | +41.6% | +159.8% | +53.3% | +69.1% |  | +72.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +51.7% | +44.1% | +179.7% | +73.5% | +90.3% |  | +87.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +54.9% | +54.3% | +201.6% | +83.3% | +95.2% |  | +97.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +58.2% | +64.7% | +222.3% | +87.9% | +97.1% |  | +106.0% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +27.3% | +40.7% | +150.6% | +38.7% | +65.0% |  | +64.5% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +27.4% | +41.1% | +143.9% | +40.6% | +62.9% |  | +63.2% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +27.9% | +49.7% | +162.5% | +45.6% | +71.9% |  | +71.5% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +58.5% | +71.0% | +236.6% | +70.7% | +105.4% |  | +108.5% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +29.9% | +32.9% | +122.0% | +34.9% | +55.2% |  | +55.0% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +30.3% | +34.2% | +118.4% | +35.6% | +52.4% |  | +54.2% |
| G15.Q75.G67 | month-end | drift | storm | +29.2% | +48.8% | +150.2% | +37.3% | +64.1% |  | +65.9% |
| G15.Q75.G67 | month-end | monthly EW | storm | +29.2% | +49.8% | +138.3% | +38.3% | +59.3% |  | +63.0% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +28.3% | +30.0% | +105.0% | +33.4% | +42.9% |  | +47.9% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +27.4% | +12.4% | +75.6% | +28.5% | +27.6% |  | +34.3% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +29.2% | +33.5% | +118.1% | +36.7% | +46.8% |  | +52.9% |
| G15.Q75.G67 | month-end | monthly EW | none | +31.0% | +57.6% | +168.5% | +45.6% | +67.9% |  | +74.1% |
| Ab10.U75.An30 | daily | drift | storm | +23.2% | +43.4% | +120.5% | +40.9% | +49.1% |  | +55.4% |
| Ab10.U75.An30 | daily | monthly EW | storm | +22.6% | +44.6% | +114.4% | +40.5% | +43.7% |  | +53.1% |
| Ab10.U75.An30 | daily, 3-day confirmation | drift | storm | +23.1% | +15.7% | +127.2% | +46.1% | +54.5% |  | +53.3% |
| Ab10.U75.An30 | daily, 3-day confirmation | monthly EW | storm | +22.6% | +16.3% | +119.2% | +44.0% | +50.6% |  | +50.5% |
| Ab10.U75.An30 | daily, 5-day confirmation | drift | storm | +17.8% | +21.1% | +118.4% | +49.3% | +57.9% |  | +52.9% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm | +17.0% | +20.9% | +110.5% | +49.4% | +55.8% |  | +50.7% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +14.9% | +18.5% | +106.9% | +51.0% | +54.4% |  | +49.1% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm + trend half | +16.3% | +5.6% | +83.0% | +42.9% | +39.9% |  | +37.5% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | storm + trend out | +15.6% | -8.1% | +58.3% | +36.5% | +25.2% |  | +25.5% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | trend half | +16.3% | +8.9% | +86.7% | +39.7% | +43.7% |  | +39.1% |
| Ab10.U75.An30 | daily, 5-day confirmation | monthly EW | none | +17.0% | +28.1% | +119.0% | +53.4% | +64.4% |  | +56.4% |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | drift | storm | +21.5% | +36.9% | +106.9% | +50.7% | +59.8% |  | +55.2% |
| Ab10.U75.An30 | daily, 5-day confirmation, list join | monthly EW | storm | +20.7% | +36.3% | +99.0% | +50.6% | +57.4% |  | +52.8% |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +19.4% | +27.1% | +104.8% | +30.9% | +43.4% |  | +45.1% |
| Ab10.U75.An30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +19.2% | +27.7% | +98.6% | +31.0% | +40.6% |  | +43.4% |
| Ab10.U75.An30 | month-end | drift | storm | +17.4% | +39.8% | +131.0% | +54.0% | +58.1% |  | +60.0% |
| Ab10.U75.An30 | month-end | monthly EW | storm | +17.4% | +39.9% | +118.8% | +53.5% | +51.1% |  | +56.1% |
| Ab10.U75.An30 | month-end | monthly EW | storm + trend half | +17.4% | +22.3% | +88.0% | +46.9% | +38.3% |  | +42.6% |
| Ab10.U75.An30 | month-end | monthly EW | storm + trend out | +17.4% | +6.4% | +60.8% | +40.4% | +25.9% |  | +30.2% |
| Ab10.U75.An30 | month-end | monthly EW | trend half | +17.4% | +25.5% | +100.4% | +52.4% | +41.8% |  | +47.5% |
| Ab10.U75.An30 | month-end | monthly EW | none | +17.4% | +47.0% | +147.4% | +62.3% | +58.9% |  | +66.6% |
| Db10.U75.Dn30 | daily | drift | storm | +22.8% | +40.5% | +128.6% | +41.4% | +58.8% |  | +58.4% |
| Db10.U75.Dn30 | daily | monthly EW | storm | +22.1% | +41.4% | +124.3% | +41.1% | +54.9% |  | +56.8% |
| Db10.U75.Dn30 | daily, 3-day confirmation | drift | storm | +23.2% | +17.0% | +128.6% | +45.4% | +58.9% |  | +54.6% |
| Db10.U75.Dn30 | daily, 3-day confirmation | monthly EW | storm | +22.8% | +17.4% | +121.0% | +43.5% | +56.6% |  | +52.2% |
| Db10.U75.Dn30 | daily, 5-day confirmation | drift | storm | +19.3% | +20.3% | +120.0% | +48.1% | +61.5% |  | +53.8% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | storm | +18.5% | +20.0% | +112.3% | +48.4% | +60.4% |  | +51.9% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +16.6% | +18.0% | +108.7% | +48.4% | +58.7% |  | +50.1% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend half | +17.8% | +4.9% | +84.6% | +41.9% | +43.1% |  | +38.5% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | storm + trend out | +17.1% | -8.8% | +59.7% | +35.6% | +27.2% |  | +26.2% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | trend half | +17.8% | +8.1% | +88.4% | +38.8% | +47.1% |  | +40.0% |
| Db10.U75.Dn30 | daily, 5-day confirmation | monthly EW | none | +18.5% | +27.2% | +120.9% | +52.3% | +69.2% |  | +57.6% |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | drift | storm | +23.2% | +34.1% | +114.3% | +48.7% | +66.9% |  | +57.4% |
| Db10.U75.Dn30 | daily, 5-day confirmation, list join | monthly EW | storm | +22.4% | +33.7% | +106.8% | +49.1% | +64.3% |  | +55.3% |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +19.4% | +26.3% | +110.0% | +34.8% | +44.5% |  | +47.0% |
| Db10.U75.Dn30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +19.2% | +27.2% | +104.5% | +35.1% | +41.8% |  | +45.5% |
| Db10.U75.Dn30 | month-end | drift | storm | +17.4% | +35.3% | +139.9% | +51.6% | +63.7% |  | +61.6% |
| Db10.U75.Dn30 | month-end | monthly EW | storm | +17.4% | +36.1% | +126.9% | +51.6% | +57.4% |  | +57.9% |
| Db10.U75.Dn30 | month-end | monthly EW | storm + trend half | +17.4% | +19.0% | +95.0% | +44.8% | +42.5% |  | +43.7% |
| Db10.U75.Dn30 | month-end | monthly EW | storm + trend out | +17.4% | +3.7% | +66.7% | +38.2% | +28.4% |  | +30.9% |
| Db10.U75.Dn30 | month-end | monthly EW | trend half | +17.4% | +22.1% | +107.8% | +51.2% | +46.2% |  | +49.0% |
| Db10.U75.Dn30 | month-end | monthly EW | none | +17.4% | +43.0% | +156.5% | +61.9% | +65.6% |  | +68.9% |
| Ab8.Q75.An30 | daily | drift | storm | +13.6% | +47.6% | +148.7% | +39.3% | +45.2% |  | +58.9% |
| Ab8.Q75.An30 | daily | monthly EW | storm | +14.0% | +49.5% | +146.7% | +40.9% | +41.5% |  | +58.5% |
| Ab8.Q75.An30 | daily, 3-day confirmation | drift | storm | +8.0% | +41.8% | +182.0% | +43.3% | +43.9% |  | +63.8% |
| Ab8.Q75.An30 | daily, 3-day confirmation | monthly EW | storm | +7.8% | +42.8% | +177.2% | +43.1% | +42.0% |  | +62.6% |
| Ab8.Q75.An30 | daily, 5-day confirmation | drift | storm | +7.7% | +44.8% | +171.3% | +43.9% | +42.3% |  | +62.0% |
| Ab8.Q75.An30 | daily, 5-day confirmation | monthly EW | storm | +7.4% | +44.9% | +162.8% | +45.5% | +40.8% |  | +60.3% |
| Ab8.Q75.An30 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +4.7% | +42.8% | +159.4% | +47.2% | +39.0% |  | +58.6% |
| Ab8.Q75.An30 | daily, 5-day confirmation | monthly EW | storm + trend half | +7.7% | +28.1% | +123.5% | +41.0% | +26.9% |  | +45.5% |
| Ab8.Q75.An30 | daily, 5-day confirmation | monthly EW | storm + trend out | +8.0% | +13.0% | +89.2% | +36.5% | +13.9% |  | +32.1% |
| Ab8.Q75.An30 | daily, 5-day confirmation | monthly EW | trend half | +8.0% | +31.7% | +128.9% | +39.0% | +30.3% |  | +47.6% |
| Ab8.Q75.An30 | daily, 5-day confirmation | monthly EW | none | +7.8% | +52.7% | +175.0% | +51.0% | +48.4% |  | +67.0% |
| Ab8.Q75.An30 | daily, 5-day confirmation, list join | drift | storm | +14.9% | +48.1% | +156.1% | +44.7% | +55.4% |  | +63.8% |
| Ab8.Q75.An30 | daily, 5-day confirmation, list join | monthly EW | storm | +14.6% | +48.4% | +149.4% | +46.5% | +54.5% |  | +62.7% |
| Ab8.Q75.An30 | daily, Breakout/Pullback/Ignition events only | drift | storm | +8.9% | +31.5% | +134.8% | +33.3% | +40.5% |  | +49.8% |
| Ab8.Q75.An30 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +9.0% | +32.9% | +132.4% | +33.3% | +38.4% |  | +49.2% |
| Ab8.Q75.An30 | month-end | drift | storm | +19.7% | +58.4% | +156.2% | +43.2% | +45.5% |  | +64.6% |
| Ab8.Q75.An30 | month-end | monthly EW | storm | +19.6% | +59.4% | +142.1% | +43.9% | +40.1% |  | +61.0% |
| Ab8.Q75.An30 | month-end | monthly EW | storm + trend half | +19.6% | +38.2% | +108.0% | +39.3% | +31.4% |  | +47.3% |
| Ab8.Q75.An30 | month-end | monthly EW | storm + trend out | +19.6% | +19.4% | +77.8% | +34.8% | +22.9% |  | +34.9% |
| Ab8.Q75.An30 | month-end | monthly EW | trend half | +19.6% | +42.1% | +121.0% | +42.9% | +35.0% |  | +52.1% |
| Ab8.Q75.An30 | month-end | monthly EW | none | +19.6% | +68.1% | +172.2% | +51.5% | +47.5% |  | +71.8% |
| G15.U75.G67 | daily | drift | storm | +0.3% | +48.2% | +119.1% | +40.3% | +67.4% |  | +55.1% |
| G15.U75.G67 | daily | monthly EW | storm | +0.3% | +49.2% | +113.3% | +37.9% | +65.8% |  | +53.3% |
| G15.U75.G67 | daily, 3-day confirmation | drift | storm | +32.0% | +17.8% | +120.0% | +53.4% | +72.9% |  | +59.2% |
| G15.U75.G67 | daily, 3-day confirmation | monthly EW | storm | +32.7% | +18.4% | +112.5% | +47.4% | +71.4% |  | +56.5% |
| G15.U75.G67 | daily, 5-day confirmation | drift | storm | +30.3% | +25.5% | +110.5% | +57.1% | +74.8% |  | +59.6% |
| G15.U75.G67 | daily, 5-day confirmation | monthly EW | storm | +30.5% | +25.6% | +104.1% | +52.3% | +73.7% |  | +57.3% |
| G15.U75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +29.3% | +24.0% | +102.2% | +54.6% | +72.4% |  | +56.5% |
| G15.U75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +28.7% | +10.3% | +77.4% | +45.5% | +56.1% |  | +43.6% |
| G15.U75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +26.8% | -3.6% | +53.5% | +38.9% | +39.8% |  | +31.1% |
| G15.U75.G67 | daily, 5-day confirmation | monthly EW | trend half | +28.7% | +13.7% | +81.1% | +44.3% | +60.5% |  | +45.6% |
| G15.U75.G67 | daily, 5-day confirmation | monthly EW | none | +30.5% | +33.1% | +112.4% | +56.6% | +83.2% |  | +63.2% |
| G15.U75.G67 | daily, 5-day confirmation, list join | drift | storm | +32.7% | +41.4% | +105.9% | +52.8% | +75.3% |  | +61.6% |
| G15.U75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +33.1% | +41.3% | +99.9% | +48.1% | +73.1% |  | +59.1% |
| G15.U75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +27.9% | +33.7% | +94.8% | +31.6% | +56.0% |  | +48.8% |
| G15.U75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +28.2% | +34.4% | +88.7% | +31.0% | +52.9% |  | +47.0% |
| G15.U75.G67 | month-end | drift | storm | +32.5% | +46.2% | +130.4% | +51.5% | +70.9% |  | +66.3% |
| G15.U75.G67 | month-end | monthly EW | storm | +32.8% | +46.6% | +121.4% | +50.2% | +65.3% |  | +63.3% |
| G15.U75.G67 | month-end | monthly EW | storm + trend half | +30.9% | +28.1% | +90.3% | +44.0% | +49.7% |  | +48.6% |
| G15.U75.G67 | month-end | monthly EW | storm + trend out | +29.0% | +11.4% | +62.7% | +37.8% | +35.0% |  | +35.2% |
| G15.U75.G67 | month-end | monthly EW | trend half | +31.8% | +31.5% | +102.6% | +49.4% | +53.6% |  | +53.8% |
| G15.U75.G67 | month-end | monthly EW | none | +34.7% | +54.1% | +149.7% | +59.0% | +73.9% |  | +74.3% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -1.5% | -24.7% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm [executed one close later] | -1.5% | -25.9% | -23.5% | -23.8% | -28.4% | -27.4% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -1.5% | -24.9% | -24.1% | -22.8% | -26.3% | -24.0% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -1.5% | -25.3% | -24.1% | -22.9% | -26.3% | -24.0% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -1.5% | -23.2% | -24.4% | -26.2% | -27.6% | -31.0% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -1.5% | -24.0% | -24.9% | -27.6% | -27.1% | -29.6% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -1.5% | -26.9% | -24.8% | -26.4% | -26.1% | -32.5% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -1.5% | -26.5% | -24.7% | -25.2% | -25.4% | -29.2% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -1.5% | -26.3% | -24.6% | -25.2% | -27.1% | -29.2% |
| G15.Q75.G67 | storm + trend half | -0.8% | -26.3% | -20.5% | -23.5% | -24.2% | -25.3% |
| G15.Q75.G67 | storm + trend out | 0.0% | -28.6% | -16.0% | -23.5% | -21.6% | -24.2% |
| G15.Q75.G67 | trend half | -16.7% | -28.2% | -25.4% | -27.5% | -24.6% | -25.3% |
| G15.Q75.G67 | none | -31.0% | -28.5% | -34.6% | -30.3% | -27.6% | -28.0% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -1.5% | -19.4% | -16.1% | -22.3% | -20.4% | -20.5% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -1.5% | -20.2% | -18.4% | -23.5% | -23.2% | -26.0% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -8.7% | -19.4% | -16.1% | -26.9% | -20.4% | -20.5% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -1.5% | -22.6% | -20.6% | -18.3% | -20.9% | -14.3% |
| G15.Q75.G67 | storm, V-shape 2x all | -1.5% | -24.7% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -1.5% | -24.7% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -1.5% | -24.7% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm + V 1x all | -1.5% | -24.7% | -24.9% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm + V 2x top-quartile | -1.5% | -24.7% | -24.9% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm + V 2x all | -1.5% | -24.7% | -24.9% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm + V 3x top-quartile | -1.5% | -24.7% | -24.9% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -1.5% | -24.7% | -24.9% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm + V stop-sized all | -1.5% | -24.7% | -24.9% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -1.5% | -24.7% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm + V 2x all, index exit | -1.5% | -24.7% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -1.5% | -24.7% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -1.5% | -24.7% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -1.5% | -24.7% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -1.5% | -24.7% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm, 2x in V windows | -1.5% | -24.7% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -1.5% | -24.7% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -1.5% | -24.7% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -1.5% | -24.7% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -1.5% | -24.7% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -1.5% | -24.7% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -1.5% | -24.7% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -1.5% | -24.7% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -1.5% | -24.7% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -1.5% | -24.7% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -1.5% | -24.7% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -1.5% | -24.7% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | -1.5% | -24.7% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | -1.5% | -24.7% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | -1.5% | -24.7% | -25.1% | -23.5% | -26.9% | -28.0% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | -1.5% | -24.7% | -25.1% | -23.5% | -26.9% | -28.0% |
| Ab10.U75.An30 | storm | -1.5% | -24.0% | -23.7% | -20.6% | -26.9% | -25.5% |
| Ab10.U75.An30 | storm [executed one close later] | -1.5% | -25.1% | -22.1% | -21.1% | -28.4% | -24.6% |
| Ab10.U75.An30 | storm + trend half | -0.8% | -25.8% | -20.0% | -20.6% | -24.0% | -22.8% |
| Ab10.U75.An30 | storm + trend out | 0.0% | -28.3% | -16.4% | -20.6% | -21.3% | -22.8% |
| Ab10.U75.An30 | trend half | -17.0% | -27.6% | -23.1% | -27.4% | -24.4% | -22.8% |
| Ab10.U75.An30 | none | -31.4% | -27.7% | -29.9% | -32.3% | -27.6% | -25.5% |
| Db10.U75.Dn30 | storm | -1.5% | -24.0% | -24.0% | -20.6% | -26.8% | -26.4% |
| Db10.U75.Dn30 | storm [executed one close later] | -1.5% | -25.1% | -22.5% | -21.1% | -28.3% | -25.5% |
| Db10.U75.Dn30 | storm + trend half | -0.8% | -25.8% | -20.3% | -20.6% | -23.9% | -23.3% |
| Db10.U75.Dn30 | storm + trend out | 0.0% | -28.3% | -16.7% | -20.6% | -21.2% | -22.9% |
| Db10.U75.Dn30 | trend half | -17.1% | -27.6% | -23.4% | -27.4% | -24.3% | -23.3% |
| Db10.U75.Dn30 | none | -32.1% | -27.6% | -30.2% | -32.3% | -27.5% | -26.4% |
| Ab8.Q75.An30 | storm | -1.5% | -25.4% | -24.4% | -23.5% | -25.6% | -28.0% |
| Ab8.Q75.An30 | storm [executed one close later] | -1.5% | -27.7% | -22.5% | -24.1% | -27.1% | -27.4% |
| Ab8.Q75.An30 | storm + trend half | -0.8% | -27.4% | -19.9% | -23.5% | -23.0% | -25.3% |
| Ab8.Q75.An30 | storm + trend out | 0.0% | -30.0% | -15.5% | -23.5% | -20.6% | -24.2% |
| Ab8.Q75.An30 | trend half | -18.0% | -28.5% | -25.0% | -27.6% | -23.3% | -25.3% |
| Ab8.Q75.An30 | none | -33.6% | -27.8% | -34.3% | -30.4% | -26.2% | -28.0% |
| G15.U75.G67 | storm | -1.5% | -24.4% | -23.8% | -21.0% | -26.3% | -26.4% |
| G15.U75.G67 | storm [executed one close later] | -1.5% | -25.1% | -22.3% | -21.7% | -27.9% | -25.5% |
| G15.U75.G67 | storm + trend half | -0.8% | -26.4% | -20.1% | -21.0% | -23.6% | -23.3% |
| G15.U75.G67 | storm + trend out | 0.0% | -29.1% | -16.5% | -21.0% | -21.0% | -22.9% |
| G15.U75.G67 | trend half | -16.0% | -28.1% | -23.3% | -26.9% | -24.0% | -23.3% |
| G15.U75.G67 | none | -29.7% | -27.9% | -30.1% | -32.4% | -27.0% | -26.4% |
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
