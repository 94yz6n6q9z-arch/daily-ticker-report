# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-02 02:33 UTC · 229 month-ends 2007-12-31 → 2026-12-31 · 1202 tickers with prices · 1229 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 15888 | +0.5% | +1.5% | +2.9% | +6.2% | 50% | +18.3% | +0.9% |
| 2 | 16142 | +0.2% | +0.6% | +1.4% | +3.2% | 49% | +15.3% | -2.2% |
| 3 | 16193 | +0.3% | +0.7% | +1.1% | +2.3% | 49% | +14.3% | -3.1% |
| 4 | 16259 | +0.3% | +0.9% | +1.7% | +3.6% | 51% | +15.6% | -1.8% |
| 5 | 16228 | +0.3% | +0.8% | +1.7% | +3.6% | 51% | +15.6% | -1.7% |
| 6 | 16193 | +0.4% | +1.2% | +2.5% | +5.0% | 53% | +17.0% | -0.4% |
| 7 | 16134 | +0.4% | +1.2% | +2.5% | +5.7% | 53% | +17.8% | +0.3% |
| 8 | 16110 | +0.6% | +1.7% | +3.6% | +6.7% | 53% | +18.8% | +1.4% |
| 9 | 15980 | +0.6% | +1.7% | +3.8% | +7.8% | 55% | +19.9% | +2.5% |
| 10 | 15761 | +0.7% | +2.3% | +4.7% | +9.6% | 56% | +21.6% | +4.3% |

Top decile minus bottom decile, 12M excess return: **+3.4 pp**; rank correlation of decile vs 12M excess: **0.73**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 151061 | 12.9% | 2.8% | 5.5% |
| Score decile 10 | 14782 | 18.3% | 4.7% | 7.7% |
| Score decile 1 | 14915 | 15.0% | 4.0% | 6.0% |
| Score top quintile ∩ buy state | 10470 | 17.8% | 4.7% | 6.9% |
| Score top decile ∩ buy state | 5431 | 19.0% | 5.8% | 7.9% |
| Financials lane top decile ∩ buy state | 850 | 13.6% | 1.2% | 4.1% |
| Current gates proxy | 13431 | 16.3% | 4.8% | 8.7% |
| Inflection (buy state + accelerating growth) | 17727 | 15.6% | 4.0% | 5.9% |
| Score top quintile ∩ buy state OR Inflection | 22947 | 15.4% | 3.6% | 5.6% |
| Buy state, any score (all tickers) | 59128 | 12.7% | 2.9% | 5.5% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +11.6% / 60% (n=9158)
- 2020–22: +3.8% / 48% (n=2704)
- 2023–26: +8.7% / 50% (n=2920)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 84177 | +0.7% / +0.3% | 51% | +2.0% / +0.9% | 53% | +7.0% / +1.7% | 53% | +0.1% | +0.4% |
| Caution | 40631 | +0.2% / +0.1% | 51% | +0.7% / +0.0% | 50% | +2.9% / -0.5% | 49% | -0.1% | -1.2% |
| Ignition | 18 | +2.7% / +1.4% | 61% | +7.0% / +0.3% | 50% | +21.1% / +1.7% | 53% | +2.8% | +18.2% |
| Pullback-buy | 382 | +0.1% / -0.6% | 47% | +1.4% / -0.2% | 49% | +5.8% / +0.7% | 51% | -0.1% | +1.7% |
| Breakout | 7786 | +0.2% / -0.1% | 50% | +0.5% / -0.5% | 48% | +5.4% / +0.6% | 51% | -0.1% | +1.9% |
| Confirmed trend | 55014 | +0.3% / +0.0% | 50% | +0.9% / -0.0% | 50% | +5.3% / +0.6% | 51% | +0.1% | +1.8% |
| Base | 60652 | +0.1% / -0.1% | 50% | +0.3% / -0.2% | 49% | +1.9% / -0.5% | 49% | -0.2% | -1.6% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 8987 | +0.9% | +2.8% | +11.1% | 59% |
| Caution | 5032 | +0.3% | +1.7% | +7.2% | 54% |
| Pullback-buy | 86 | +2.4% | +3.5% | +9.5% | 56% |
| Breakout | 1353 | +0.5% | +1.1% | +9.2% | 54% |
| Confirmed trend | 9588 | +0.7% | +2.0% | +9.4% | 54% |
| Base | 6732 | +0.6% | +1.3% | +5.7% | 54% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2007-12-31 → 2026-11-30 (228 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +11.8% | +19.1% | 0.68 | -22.2% | 50% | 5 |
| Financials lane: top quintile ∩ Buy state | +10.4% | +17.3% | 0.66 | -33.4% | 57% | 9 |
| Score top decile | +18.1% | +20.0% | 0.94 | -49.6% | 66% | 69 |
| Score top quintile ∩ Buy state | +16.5% | +18.8% | 0.91 | -47.2% | 65% | 50 |
| Score top decile ∩ Buy state | +19.1% | +20.4% | 0.97 | -47.6% | 64% | 26 |
| Score top decile ∩ Confirmed trend | +20.6% | +20.6% | 1.02 | -44.1% | 64% | 22 |
| Buy state only (all tickers) | +12.2% | +15.4% | 0.83 | -47.1% | 66% | 276 |
| Inflection (buy state + accelerating growth) | +13.9% | +17.4% | 0.84 | -49.5% | 63% | 83 |
| Score top quintile ∩ Buy state OR Inflection | +13.8% | +16.9% | 0.85 | -49.1% | 63% | 107 |
| Current gates proxy (beat≥2Q, rev≥20%) | +20.2% | +21.1% | 0.98 | -55.6% | 64% | 65 |
| 12-1 momentum top decile (all) | +18.4% | +20.0% | 0.95 | -51.5% | 68% | 109 |
| Scored universe (equal weight) | +14.5% | +16.9% | 0.89 | -45.5% | 67% | 702 |
| All tickers (equal weight) | +13.3% | +17.2% | 0.82 | -48.7% | 65% | 1085 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +22.4% | +17.7% | 1.24 | -23.3% | 60% | 26 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +23.3% | +17.9% | 1.27 | -24.2% | 59% | 22 |
| Score top decile + NDX storm-warning regime | +20.1% | +16.0% | 1.23 | -21.3% | 60% | 69 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +17.8% | +15.0% | 1.17 | -19.3% | 58% | 83 |
| Scored universe (equal weight) + NDX storm-warning regime | +15.7% | +13.4% | 1.16 | -18.4% | 61% | 702 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +22.5% | +17.8% | 1.24 | -21.3% | 60% | 26 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +23.4% | +18.1% | 1.26 | -22.5% | 59% | 22 |
| Score top decile + NDX storm-warning, all-or-nothing | +20.3% | +16.2% | 1.23 | -21.3% | 60% | 69 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +17.8% | +15.2% | 1.16 | -21.4% | 59% | 83 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +15.7% | +13.7% | 1.14 | -23.0% | 61% | 702 |
| S&P 500 | +8.7% | +15.6% | 0.62 | -47.5% | 63% |  |
| S&P 500 + NDX storm-warning regime | +11.0% | +12.7% | 0.89 | -19.1% | 57% |  |
| MSCI ACWI (ETF) | +8.1% | +16.5% | 0.55 | -51.7% | 62% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **2267** across 950 tickers (1722 episodes in names with fundamentals). Median gain 175%, median length 615 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 2267 | 92% | **73%** | 40% | 43% |
| Technical buy state (any) | with fundamentals | 1722 | 94% | **76%** | 41% | 44% |
| Score top quintile | with fundamentals | 1722 | 51% | **40%** | 32% |  |
| Score top quintile ∩ buy state | with fundamentals | 1722 | 43% | **29%** | 16% | 31% |
| Current gates proxy | with fundamentals | 1722 | 32% | **20%** | 14% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 1722 | 73% | **50%** | 26% | 35% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 1722 | 79% | **56%** | 29% | 37% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=2218): median drawdown from peak when the state first turned Caution/Exit **-17%**; median worst drawdown in the 12 months after the peak -38%; episodes with no Caution/Exit within the sample: 2%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2008 | 303 | 23% | 31% | 39% | 65% |
| 2009 | 124 | 20% | 35% | 44% | 58% |
| 2010 | 25 | 36% | 52% | 52% | 64% |
| 2011 | 40 | 28% | 57% | 60% | 75% |
| 2012 | 109 | 30% | 50% | 56% | 90% |
| 2013 | 32 | 44% | 47% | 53% | 91% |
| 2014 | 16 | 44% | 50% | 62% | 94% |
| 2015 | 24 | 54% | 79% | 88% | 96% |
| 2016 | 89 | 34% | 67% | 71% | 88% |
| 2017 | 30 | 50% | 73% | 80% | 93% |
| 2018 | 30 | 70% | 90% | 93% | 100% |
| 2019 | 54 | 57% | 67% | 78% | 87% |
| 2020 | 409 | 18% | 45% | 48% | 70% |
| 2021 | 9 | 11% | 33% | 33% | 44% |
| 2022 | 124 | 51% | 65% | 69% | 79% |
| 2023 | 83 | 36% | 69% | 72% | 88% |
| 2024 | 86 | 42% | 71% | 79% | 91% |
| 2025 | 117 | 20% | 56% | 60% | 85% |
| 2026 | 18 | 0% | 0% | 0% | 6% |

**The 25 largest episodes (names with fundamentals):**

| Ticker | Start | Peak | Gain | Score+state flag | Captured | Inflection flag | Captured | Union caught | Exit drawdown |
|---|---|---|---:|---|---:|---|---:|---|---:|
| 5803.T | 2020-03-12 | 2026-05-13 | +12901% | 2025-02-28 | 5% | 2021-08-31 | 44% | yes | -40% |
| ESLT.TA | 2010-03-25 | 2011-04-04 | +8352% | – |  | 2011-03-31 | 0% | no | -99% |
| SHOP.TO | 2016-01-13 | 2021-11-19 | +7789% | 2017-01-31 | 42% | 2016-07-29 | 63% | yes | -20% |
| SMCI | 2020-03-18 | 2024-03-13 | +7335% | 2022-08-31 | 24% | 2021-02-26 | 48% | yes | -34% |
| FIX | 2020-03-16 | 2026-06-22 | +6683% | 2021-01-29 | 56% | 2021-01-29 | 56% | yes | -25% |
| SNDK | 2025-02-13 | 2026-06-25 | +6386% | 2026-05-29 | 1% | 2026-01-30 | 5% | yes | -48% |
| 285A.T | 2024-12-18 | 2026-06-22 | +6359% | 2026-05-29 | 1% | 2026-02-27 | 6% | yes | -57% |
| DIM.PA | 2012-03-22 | 2021-09-10 | +5991% | 2013-07-31 | 43% | 2015-10-30 | 17% | yes | -16% |
| TDG | 2008-10-27 | 2020-01-23 | +5776% | 2009-08-31 | 57% | 2009-08-31 | 57% | yes | -51% |
| 0027.HK | 2008-09-29 | 2014-01-17 | +5528% | 2010-04-30 | 39% | 2010-08-31 | 23% | yes | -27% |
| VIPS | 2012-03-23 | 2015-04-10 | +5355% | 2013-03-29 | 17% | 2013-03-29 | 17% | yes | -26% |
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
| RKLB | 2023-10-11 | 2026-05-27 | +3010% | 2025-12-31 | 4% | 2024-09-30 | 48% | yes | -32% |
| CSU.TO | 2008-10-27 | 2015-07-29 | +2944% | 2009-06-30 | 60% | 2010-05-31 | 42% | yes | -10% |
| NEM.DE | 2012-07-26 | 2020-06-03 | +2906% | 2012-12-31 | 78% | – |  | yes | 1% |
| 2382.HK | 2013-11-08 | 2018-06-12 | +2650% | 2014-06-30 | 57% | 2014-06-30 | 57% | yes | -25% |
| LONN.SW | 2012-05-22 | 2021-09-06 | +2599% | 2014-08-29 | 29% | 2012-12-31 | 71% | yes | -21% |
| LITE | 2023-11-27 | 2026-10-06 | +2535% | 2026-09-30 | 1% | 2024-07-31 | 82% | yes | -26% |
| SRT3.DE | 2014-08-20 | 2021-09-08 | +2500% | 2016-02-29 | 40% | 2015-06-30 | 57% | yes | -24% |
| BE | 2023-12-11 | 2026-06-22 | +2460% | 2025-10-31 | 7% | 2025-10-31 | 7% | yes | -40% |
| BAMI.MI | 2020-03-12 | 2026-08-06 | +2370% | – |  | 2021-05-31 | 31% | yes | -23% |

## 7. Daily cadence — buy the day the confirmation prints (vs acting at month-ends)

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.


**Universe: core list + fintech add-on** (financials-lane names in the pooled growth top 5% with quality above the bottom quarter join the list; exclusions kept).

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +19.0% | -37.5% | 2026-11-20 | 1.08 | 2285 | 37% | +6.3% | -2.4% | 6% | 0% | 56 / 95 | 31.9 | 56 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +18.5% | -35.0% | 2026-11-20 | 1.09 | 2285 | 37% | +6.3% | -2.4% | 6% | 0% | 56 / 95 | 31.9 | 56 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +19.0% | -28.9% | 2018-12-24 | 1.12 | 2026 | 38% | +6.8% | -2.2% | 6% | 0% | 69 / 103 | 30.6 | 56 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +20.2% | -31.6% | 2026-11-20 | 1.13 | 1367 | 43% | +9.9% | -2.6% | 9% | 0% | 104 / 143 | 28.9 | 56 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +19.8% | -28.9% | 2026-11-20 | 1.15 | 1367 | 43% | +9.9% | -2.6% | 9% | 0% | 104 / 143 | 28.9 | 56 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +18.9% | -28.3% | 2011-10-07 | 1.12 | 1242 | 42% | +8.6% | -2.9% | 9% | 0% | 104 / 143 | 26.4 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +20.3% | -28.0% | 2018-12-24 | 1.12 | 1143 | 46% | +11.8% | -1.6% | 10% | 1% | 127 / 171 | 28.9 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +20.0% | -27.1% | 2018-12-24 | 1.15 | 1143 | 46% | +11.8% | -1.6% | 10% | 1% | 127 / 171 | 28.9 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +19.5% | -28.0% | 2023-03-13 | 1.12 | 1143 | 47% | +11.8% | -1.4% | 10% | 1% | 127 / 171 | 28.9 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +18.6% | -27.6% | 2018-12-24 | 1.09 | 1081 | 45% | +10.1% | -2.3% | 10% | 0% | 122 / 165 | 26.2 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +20.2% | -27.8% | 2018-12-24 | 1.20 | 1362 | 47% | +11.8% | -1.5% | 10% | 1% | 129 / 175 | 35.2 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +20.3% | -28.1% | 2018-12-24 | 1.22 | 1414 | 47% | +12.0% | -1.4% | 10% | 1% | 131 / 177 | 37.0 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +20.4% | -26.7% | 2011-10-03 | 1.22 | 1110 | 49% | +25.4% | -0.7% | 14% | 3% | 185 / 316 | 51.8 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +21.1% | -26.1% | 2011-10-03 | 1.23 | 1048 | 47% | +21.7% | -1.2% | 13% | 3% | 155 / 273 | 42.2 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +20.8% | -30.5% | 2011-11-25 | 1.16 | 1134 | 46% | +14.1% | -1.6% | 11% | 2% | 132 / 189 | 31.6 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +21.0% | -28.6% | 2018-12-24 | 1.19 | 1139 | 46% | +14.2% | -1.6% | 11% | 2% | 131 / 186 | 31.3 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +21.3% | -28.3% | 2018-12-24 | 1.20 | 1154 | 46% | +14.7% | -1.7% | 11% | 2% | 132 / 186 | 31.6 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +17.8% | -27.6% | 2018-12-24 | 1.16 | 1143 | 46% | +11.8% | -1.6% | 10% | 1% | 127 / 171 | 28.9 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +15.5% | -30.6% | 2019-03-04 | 1.07 | 1143 | 46% | +11.8% | -1.6% | 10% | 1% | 127 / 171 | 28.9 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +17.3% | -30.9% | 2022-06-13 | 1.07 | 1143 | 46% | +11.8% | -1.6% | 10% | 1% | 127 / 171 | 28.9 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +18.4% | -49.1% | 2009-03-20 | 0.93 | 1143 | 46% | +11.8% | -1.6% | 10% | 1% | 127 / 171 | 28.9 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +17.5% | -27.3% | 2018-12-24 | 1.09 | 1177 | 48% | +8.6% | -1.0% | 8% | 1% | 105 / 150 | 26.1 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +19.2% | -27.1% | 2018-12-24 | 1.14 | 1155 | 46% | +10.7% | -1.6% | 10% | 1% | 121 / 166 | 28.3 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +20.1% | -27.3% | 2018-12-24 | 1.15 | 964 | 44% | +11.2% | -2.8% | 10% | 1% | 114 / 163 | 23.1 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +19.4% | -27.1% | 2018-12-24 | 1.15 | 1118 | 46% | +11.5% | -1.6% | 10% | 1% | 127 / 171 | 28.3 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +19.8% | -29.5% | 2023-02-24 | 1.16 | 1030 | 46% | +11.9% | -2.0% | 10% | 1% | 127 / 171 | 26.0 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +19.3% | -30.6% | 2023-03-13 | 1.14 | 945 | 45% | +11.6% | -2.2% | 10% | 1% | 125 / 169 | 23.6 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +18.6% | -30.1% | 2023-02-24 | 1.10 | 771 | 47% | +11.6% | -1.3% | 10% | 1% | 127 / 170 | 19.4 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +23.2% | -27.0% | 2018-12-24 | 1.29 | 1437 | 46% | +13.4% | -1.5% | 11% | 1% | 115 / 160 | 33.8 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +22.5% | -27.0% | 2018-12-24 | 1.25 | 1437 | 47% | +13.1% | -1.2% | 11% | 1% | 115 / 160 | 33.8 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 2-session grace before a crash is confirmed | monthly EW | storm | +23.2% | -27.0% | 2018-12-24 | 1.29 | 1437 | 46% | +13.5% | -1.5% | 11% | 1% | 116 / 160 | 33.8 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 12%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +22.9% | -27.0% | 2018-12-24 | 1.28 | 1456 | 46% | +12.5% | -1.7% | 10% | 1% | 112 / 156 | 33.5 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 15%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +22.9% | -27.0% | 2018-12-24 | 1.28 | 1456 | 46% | +12.5% | -1.7% | 10% | 1% | 112 / 156 | 33.5 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt; PCB excuse in NASDAQ crashes 10% only, 1-session grace | monthly EW | storm | +23.5% | -27.0% | 2018-12-24 | 1.29 | 1408 | 48% | +15.0% | -1.0% | 12% | 1% | 127 / 169 | 35.2 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt; PCB excuse in NASDAQ crashes 10% only, 1-session grace | monthly EW | storm [executed one close later] | +22.9% | -27.0% | 2018-12-24 | 1.25 | 1408 | 49% | +14.8% | -0.8% | 12% | 1% | 127 / 169 | 35.2 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +14.9% | -24.9% | 2011-11-25 | 1.00 | 1143 | 46% | +11.8% | -1.6% | 10% | 1% | 127 / 171 | 28.9 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +16.6% | -27.1% | 2011-11-25 | 1.07 | 1143 | 46% | +11.8% | -1.6% | 10% | 1% | 127 / 171 | 28.9 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +14.9% | -27.7% | 2022-08-26 | 0.98 | 1143 | 46% | +11.8% | -1.6% | 10% | 1% | 127 / 171 | 28.9 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +17.6% | -26.4% | 2019-01-16 | 1.12 | 1143 | 46% | +11.8% | -1.6% | 10% | 1% | 127 / 171 | 28.9 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +25.8% | -31.1% | 2023-02-24 | 1.24 | 1143 | 46% | +11.8% | -1.6% | 10% | 1% | 127 / 171 | 28.9 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +22.5% | -29.1% | 2023-02-24 | 1.19 | 1143 | 46% | +11.8% | -1.6% | 10% | 1% | 127 / 171 | 28.9 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +21.5% | -28.4% | 2023-02-24 | 1.17 | 1143 | 46% | +11.8% | -1.6% | 10% | 1% | 127 / 171 | 28.9 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +20.1% | -27.1% | 2018-12-24 | 1.16 | 1283 | 46% | +12.0% | -1.7% | 10% | 1% | 116 / 162 | 30.2 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +20.9% | -27.1% | 2018-12-24 | 1.19 | 1283 | 46% | +12.0% | -1.7% | 10% | 1% | 116 / 162 | 30.2 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +24.0% | -27.1% | 2018-12-24 | 1.28 | 1283 | 46% | +12.0% | -1.7% | 10% | 1% | 116 / 162 | 30.2 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +21.7% | -27.1% | 2018-12-24 | 1.21 | 1283 | 46% | +12.0% | -1.7% | 10% | 1% | 116 / 162 | 30.2 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +24.7% | -27.2% | 2020-04-03 | 1.29 | 1283 | 46% | +12.0% | -1.7% | 10% | 1% | 116 / 162 | 30.2 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +25.0% | -27.1% | 2018-12-24 | 1.30 | 1283 | 46% | +12.0% | -1.7% | 10% | 1% | 116 / 162 | 30.2 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +20.9% | -27.1% | 2018-12-24 | 1.18 | 1313 | 47% | +11.9% | -1.3% | 10% | 1% | 108 / 155 | 29.7 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +23.4% | -30.1% | 2020-04-03 | 1.26 | 1313 | 47% | +11.9% | -1.3% | 10% | 1% | 108 / 155 | 29.7 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +23.9% | -31.4% | 2020-04-03 | 1.26 | 1313 | 47% | +11.9% | -1.3% | 10% | 1% | 108 / 155 | 29.7 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +24.3% | -31.0% | 2020-04-03 | 1.28 | 1313 | 47% | +11.9% | -1.3% | 10% | 1% | 108 / 155 | 29.7 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +21.4% | -28.8% | 2023-03-13 | 1.17 | 1189 | 45% | +11.6% | -2.3% | 10% | 1% | 127 / 172 | 29.4 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +25.6% | -28.8% | 2023-03-13 | 1.28 | 1189 | 45% | +11.6% | -2.3% | 10% | 1% | 127 / 172 | 29.4 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +24.2% | -27.1% | 2018-12-24 | 1.27 | 1143 | 46% | +11.8% | -1.6% | 10% | 1% | 127 / 171 | 28.9 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +21.6% | -31.1% | 2023-02-24 | 1.13 | 1143 | 46% | +11.8% | -1.6% | 10% | 1% | 127 / 171 | 28.9 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +23.9% | -32.2% | 2023-10-27 | 1.16 | 1143 | 46% | +11.8% | -1.6% | 10% | 1% | 127 / 171 | 28.9 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +19.5% | -31.1% | 2023-02-24 | 1.12 | 1143 | 46% | +11.8% | -1.6% | 10% | 1% | 127 / 171 | 28.9 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +20.6% | -31.1% | 2023-02-24 | 1.07 | 1143 | 46% | +11.8% | -1.6% | 10% | 1% | 127 / 171 | 28.9 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +22.3% | -31.1% | 2023-02-24 | 1.12 | 1143 | 46% | +11.8% | -1.6% | 10% | 1% | 127 / 171 | 28.9 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +21.7% | -30.4% | 2023-10-27 | 1.15 | 1143 | 46% | +11.8% | -1.6% | 10% | 1% | 127 / 171 | 28.9 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +25.9% | -30.4% | 2023-10-27 | 1.26 | 1143 | 46% | +11.8% | -1.6% | 10% | 1% | 127 / 171 | 28.9 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +28.3% | -31.9% | 2023-10-27 | 1.29 | 1143 | 46% | +11.8% | -1.6% | 10% | 1% | 127 / 171 | 28.9 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +24.0% | -27.2% | 2023-02-22 | 1.25 | 1143 | 46% | +11.8% | -1.6% | 10% | 1% | 127 / 171 | 28.9 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +24.9% | -30.4% | 2023-10-27 | 1.20 | 1143 | 46% | +11.8% | -1.6% | 10% | 1% | 127 / 171 | 28.9 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +26.6% | -30.4% | 2023-10-27 | 1.24 | 1143 | 46% | +11.8% | -1.6% | 10% | 1% | 127 / 171 | 28.9 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +24.0% | -30.4% | 2023-10-27 | 1.19 | 1143 | 46% | +11.8% | -1.6% | 10% | 1% | 127 / 171 | 28.9 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +25.1% | -30.4% | 2023-10-27 | 1.22 | 1143 | 46% | +11.8% | -1.6% | 10% | 1% | 127 / 171 | 28.9 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +25.7% | -30.4% | 2023-10-27 | 1.23 | 1143 | 46% | +11.8% | -1.6% | 10% | 1% | 127 / 171 | 28.9 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +26.2% | -30.4% | 2023-10-27 | 1.24 | 1143 | 46% | +11.8% | -1.6% | 10% | 1% | 127 / 171 | 28.9 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm, 2x in V windows | +27.5% | -27.0% | 2018-12-24 | 1.40 | 1437 | 46% | +13.4% | -1.5% | 11% | 1% | 115 / 160 | 33.8 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +30.1% | -30.5% | 2023-10-27 | 1.36 | 1437 | 46% | +13.4% | -1.5% | 11% | 1% | 115 / 160 | 33.8 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed [executed one close later] | +28.3% | -31.3% | 2023-10-27 | 1.30 | 1437 | 47% | +13.1% | -1.2% | 11% | 1% | 115 / 160 | 33.8 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm, 2x in V windows | +28.1% | -27.0% | 2018-12-24 | 1.40 | 1408 | 48% | +15.0% | -1.0% | 12% | 1% | 127 / 169 | 35.2 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +30.9% | -30.3% | 2023-10-27 | 1.37 | 1408 | 48% | +15.0% | -1.0% | 12% | 1% | 127 / 169 | 35.2 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm, 2x in V windows | +27.6% | -28.4% | 2018-12-24 | 1.37 | 1380 | 47% | +14.9% | -1.1% | 11% | 1% | 131 / 175 | 35.5 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +30.3% | -30.3% | 2023-10-27 | 1.35 | 1380 | 47% | +14.9% | -1.1% | 11% | 1% | 131 / 175 | 35.5 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm, 2x in V windows | +27.1% | -31.4% | 2026-11-20 | 1.35 | 1431 | 46% | +14.5% | -1.7% | 11% | 1% | 127 / 172 | 36.2 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +29.9% | -31.4% | 2026-11-20 | 1.33 | 1431 | 46% | +14.5% | -1.7% | 11% | 1% | 127 / 172 | 36.2 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +27.3% | -30.5% | 2023-10-27 | 1.31 | 1437 | 46% | +13.4% | -1.5% | 11% | 1% | 115 / 160 | 33.8 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book [executed one close later] | +26.0% | -31.3% | 2023-10-27 | 1.26 | 1437 | 47% | +13.1% | -1.2% | 11% | 1% | 115 / 160 | 33.8 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +28.5% | -30.5% | 2023-10-27 | 1.33 | 1437 | 46% | +13.4% | -1.5% | 11% | 1% | 115 / 160 | 33.8 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book [executed one close later] | +27.0% | -31.3% | 2023-10-27 | 1.27 | 1437 | 47% | +13.1% | -1.2% | 11% | 1% | 115 / 160 | 33.8 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +29.2% | -30.5% | 2023-10-27 | 1.35 | 1437 | 46% | +13.4% | -1.5% | 11% | 1% | 115 / 160 | 33.8 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book [executed one close later] | +27.7% | -31.3% | 2023-10-27 | 1.29 | 1437 | 47% | +13.1% | -1.2% | 11% | 1% | 115 / 160 | 33.8 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +29.7% | -30.5% | 2023-10-27 | 1.36 | 1437 | 46% | +13.4% | -1.5% | 11% | 1% | 115 / 160 | 33.8 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +28.3% | -31.3% | 2023-10-27 | 1.31 | 1437 | 47% | +13.1% | -1.2% | 11% | 1% | 115 / 160 | 33.8 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt; PCB excuse in NASDAQ crashes 10% only, 1-session grace | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +30.5% | -30.4% | 2023-10-27 | 1.38 | 1408 | 48% | +15.0% | -1.0% | 12% | 1% | 127 / 169 | 35.2 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +20.7% | -30.8% | 2026-11-20 | 1.15 | 1313 | 46% | +12.3% | -1.2% | 10% | 1% | 129 / 173 | 33.5 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +20.3% | -29.3% | 2018-12-24 | 1.17 | 1313 | 46% | +12.3% | -1.2% | 10% | 1% | 129 / 173 | 33.5 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +19.7% | -27.9% | 2023-03-13 | 1.16 | 1315 | 46% | +11.0% | -1.5% | 9% | 0% | 122 / 164 | 31.8 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +18.4% | -48.4% | 2009-03-20 | 0.93 | 1313 | 46% | +12.3% | -1.2% | 10% | 1% | 129 / 173 | 33.5 | 56 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +26.9% | -29.3% | 2018-12-24 | 1.27 | 1313 | 46% | +12.3% | -1.2% | 10% | 1% | 129 / 173 | 33.5 | 56 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +19.9% | -35.1% | 2026-11-20 | 1.06 | 1024 | 45% | +10.7% | -2.6% | 9% | 1% | 118 / 160 | 24.0 | 56 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +19.6% | -31.7% | 2026-11-20 | 1.08 | 1024 | 45% | +10.7% | -2.6% | 9% | 1% | 118 / 160 | 24.0 | 56 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +20.0% | -29.7% | 2026-11-20 | 1.10 | 951 | 46% | +10.3% | -1.8% | 9% | 1% | 118 / 160 | 22.5 | 56 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +22.5% | -28.2% | 2023-03-13 | 1.21 | 1137 | 49% | +15.0% | -0.3% | 11% | 2% | 152 / 196 | 33.0 | 56 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +22.0% | -27.3% | 2023-03-13 | 1.23 | 1137 | 49% | +15.0% | -0.3% | 11% | 2% | 152 / 196 | 33.0 | 56 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +21.3% | -29.6% | 2023-03-13 | 1.18 | 1151 | 48% | +13.7% | -0.4% | 11% | 1% | 124 / 183 | 31.2 | 56 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +19.5% | -26.7% | 2018-12-24 | 1.22 | 1137 | 49% | +15.0% | -0.3% | 11% | 2% | 152 / 196 | 33.0 | 56 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +16.8% | -28.3% | 2019-02-13 | 1.12 | 1137 | 49% | +15.0% | -0.3% | 11% | 2% | 152 / 196 | 33.0 | 56 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +18.3% | -31.9% | 2008-10-27 | 1.08 | 1137 | 49% | +15.0% | -0.3% | 11% | 2% | 152 / 196 | 33.0 | 56 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +19.2% | -55.0% | 2008-10-27 | 0.93 | 1137 | 49% | +15.0% | -0.3% | 11% | 2% | 152 / 196 | 33.0 | 56 |
| G6.Q75.G67 | daily | Caution/Exit | drift | storm | +21.8% | -37.7% | 2026-11-20 | 1.08 | 1174 | 36% | +6.9% | -2.8% | 7% | 0% | 54 / 93 | 16.4 | 25 |
| G6.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +21.2% | -35.0% | 2026-11-20 | 1.08 | 1174 | 36% | +6.9% | -2.8% | 7% | 0% | 54 / 93 | 16.4 | 25 |
| G6.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +21.8% | -33.4% | 2026-11-20 | 1.11 | 1036 | 38% | +7.4% | -2.5% | 7% | 0% | 69 / 100 | 15.7 | 25 |
| G6.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +23.6% | -31.0% | 2023-03-13 | 1.14 | 653 | 43% | +11.2% | -2.9% | 10% | 0% | 98 / 137 | 13.8 | 25 |
| G6.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +22.9% | -30.9% | 2011-10-03 | 1.16 | 653 | 43% | +11.2% | -2.9% | 10% | 0% | 98 / 137 | 13.8 | 25 |
| G6.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +21.5% | -30.4% | 2023-03-13 | 1.09 | 583 | 42% | +9.1% | -3.7% | 9% | 0% | 99 / 137 | 12.3 | 25 |
| G6.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +23.4% | -28.3% | 2023-03-13 | 1.13 | 532 | 48% | +14.6% | -1.1% | 12% | 2% | 129 / 167 | 13.7 | 25 |
| G6.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +23.1% | -27.9% | 2023-03-13 | 1.16 | 532 | 48% | +14.6% | -1.1% | 12% | 2% | 129 / 167 | 13.7 | 25 |
| G6.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +22.9% | -27.7% | 2023-03-13 | 1.15 | 532 | 48% | +14.7% | -1.1% | 13% | 2% | 129 / 167 | 13.7 | 25 |
| G6.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +21.0% | -30.2% | 2023-10-26 | 1.06 | 496 | 46% | +10.8% | -2.3% | 10% | 1% | 121 / 158 | 12.1 | 25 |
| G6.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +20.7% | -27.5% | 2018-12-24 | 1.16 | 532 | 48% | +14.6% | -1.1% | 12% | 2% | 129 / 167 | 13.7 | 25 |
| G6.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +18.0% | -33.6% | 2019-03-04 | 1.07 | 532 | 48% | +14.6% | -1.1% | 12% | 2% | 129 / 167 | 13.7 | 25 |
| G6.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +19.5% | -33.9% | 2022-10-12 | 1.06 | 532 | 48% | +14.6% | -1.1% | 12% | 2% | 129 / 167 | 13.7 | 25 |
| G6.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +20.0% | -45.8% | 2009-07-10 | 0.93 | 532 | 48% | +14.6% | -1.1% | 12% | 2% | 129 / 167 | 13.7 | 25 |
| G6.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +27.4% | -28.7% | 2011-10-03 | 1.33 | 837 | 48% | +16.2% | -0.6% | 12% | 1% | 108 / 152 | 19.6 | 25 |
| G6.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +27.2% | -29.2% | 2025-04-07 | 1.31 | 837 | 49% | +15.8% | -0.5% | 13% | 1% | 108 / 152 | 19.6 | 25 |
| G6.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +33.4% | -31.7% | 2023-10-26 | 1.36 | 837 | 48% | +16.2% | -0.6% | 12% | 1% | 108 / 152 | 19.6 | 25 |
| G6.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +32.4% | -32.7% | 2023-10-26 | 1.33 | 837 | 49% | +15.8% | -0.5% | 13% | 1% | 108 / 152 | 19.6 | 25 |
| G6.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +23.0% | -30.7% | 2023-03-13 | 1.12 | 690 | 44% | +13.8% | -2.7% | 12% | 2% | 126 / 168 | 17.5 | 25 |
| G6.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +22.5% | -29.5% | 2023-03-13 | 1.15 | 690 | 44% | +13.8% | -2.7% | 12% | 2% | 126 / 168 | 17.5 | 25 |
| G6.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +21.7% | -31.2% | 2023-03-13 | 1.12 | 691 | 44% | +11.4% | -3.3% | 10% | 1% | 118 / 156 | 16.4 | 25 |
| G6.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +21.5% | -36.1% | 2023-10-26 | 0.98 | 505 | 46% | +12.5% | -2.3% | 10% | 1% | 119 / 157 | 12.1 | 25 |
| G6.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +21.2% | -35.4% | 2023-10-26 | 0.99 | 505 | 46% | +12.5% | -2.3% | 10% | 1% | 119 / 157 | 12.1 | 25 |
| G6.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +21.4% | -31.8% | 2026-12-17 | 0.99 | 475 | 48% | +11.9% | -1.0% | 11% | 1% | 121 / 156 | 11.3 | 25 |
| G6.Q75.G67 | month-end | Caution/Exit | drift | storm | +24.9% | -29.8% | 2023-03-13 | 1.18 | 597 | 46% | +15.9% | -1.6% | 12% | 2% | 151 / 187 | 16.8 | 25 |
| G6.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +24.1% | -28.3% | 2023-03-13 | 1.19 | 597 | 46% | +15.9% | -1.6% | 12% | 2% | 151 / 187 | 16.8 | 25 |
| G6.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +23.8% | -32.5% | 2023-03-13 | 1.14 | 606 | 46% | +13.9% | -1.9% | 11% | 1% | 123 / 172 | 15.7 | 25 |
| G6.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +21.3% | -28.9% | 2018-12-24 | 1.18 | 597 | 46% | +15.9% | -1.6% | 12% | 2% | 151 / 187 | 16.8 | 25 |
| G6.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.4% | -32.4% | 2019-02-21 | 1.08 | 597 | 46% | +15.9% | -1.6% | 12% | 2% | 151 / 187 | 16.8 | 25 |
| G6.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +20.2% | -34.4% | 2022-06-14 | 1.07 | 597 | 46% | +15.9% | -1.6% | 12% | 2% | 151 / 187 | 16.8 | 25 |
| G6.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +21.1% | -54.0% | 2008-10-27 | 0.94 | 597 | 46% | +15.9% | -1.6% | 12% | 2% | 151 / 187 | 16.8 | 25 |
| G6.U75.G67 | daily | Caution/Exit | drift | storm | +25.4% | -38.8% | 2026-11-20 | 1.13 | 863 | 35% | +7.3% | -3.2% | 7% | 0% | 49 / 92 | 12.1 | 17 |
| G6.U75.G67 | daily | Caution/Exit | monthly EW | storm | +25.1% | -36.2% | 2026-11-20 | 1.14 | 863 | 35% | +7.3% | -3.2% | 7% | 0% | 49 / 92 | 12.1 | 17 |
| G6.U75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.0% | -34.4% | 2026-11-20 | 1.11 | 758 | 37% | +7.7% | -2.8% | 7% | 0% | 66 / 99 | 11.5 | 17 |
| G6.U75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.3% | -37.7% | 2020-03-12 | 1.13 | 458 | 43% | +13.1% | -2.7% | 12% | 0% | 99 / 142 | 10.1 | 17 |
| G6.U75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.1% | -37.4% | 2020-03-12 | 1.15 | 458 | 43% | +13.1% | -2.7% | 12% | 0% | 99 / 142 | 10.1 | 17 |
| G6.U75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +21.7% | -45.9% | 2020-04-09 | 1.00 | 405 | 42% | +10.9% | -4.1% | 11% | 0% | 99 / 141 | 8.9 | 17 |
| G6.U75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.6% | -28.8% | 2023-02-22 | 1.21 | 384 | 50% | +18.2% | +0.1% | 14% | 1% | 131 / 174 | 10.4 | 17 |
| G6.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.3% | -28.3% | 2023-02-22 | 1.25 | 384 | 50% | +18.2% | +0.1% | 14% | 1% | 131 / 174 | 10.4 | 17 |
| G6.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +28.6% | -27.3% | 2023-02-22 | 1.26 | 384 | 51% | +18.4% | +0.6% | 14% | 1% | 131 / 174 | 10.4 | 17 |
| G6.U75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.7% | -32.0% | 2020-04-09 | 1.05 | 353 | 46% | +12.5% | -2.6% | 12% | 0% | 118 / 160 | 8.9 | 17 |
| G6.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.7% | -28.3% | 2023-02-22 | 1.22 | 384 | 50% | +18.2% | +0.1% | 14% | 1% | 131 / 174 | 10.4 | 17 |
| G6.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.8% | -33.6% | 2019-03-04 | 1.10 | 384 | 50% | +18.2% | +0.1% | 14% | 1% | 131 / 174 | 10.4 | 17 |
| G6.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.0% | -38.9% | 2009-10-30 | 1.11 | 384 | 50% | +18.2% | +0.1% | 14% | 1% | 131 / 174 | 10.4 | 17 |
| G6.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +23.6% | -62.4% | 2009-10-30 | 0.98 | 384 | 50% | +18.2% | +0.1% | 14% | 1% | 131 / 174 | 10.4 | 17 |
| G6.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +31.5% | -25.4% | 2025-04-07 | 1.38 | 643 | 50% | +19.2% | +0.0% | 14% | 1% | 107 / 154 | 15.3 | 17 |
| G6.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +31.7% | -27.4% | 2025-04-07 | 1.38 | 643 | 51% | +18.8% | +0.1% | 13% | 1% | 107 / 154 | 15.3 | 17 |
| G6.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +37.4% | -28.2% | 2023-10-26 | 1.41 | 643 | 50% | +19.2% | +0.0% | 14% | 1% | 107 / 154 | 15.3 | 17 |
| G6.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +37.0% | -29.0% | 2023-10-26 | 1.39 | 643 | 51% | +18.8% | +0.1% | 13% | 1% | 107 / 154 | 15.3 | 17 |
| G6.U75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.9% | -28.5% | 2023-02-22 | 1.22 | 496 | 49% | +17.8% | -1.1% | 15% | 2% | 134 / 181 | 13.7 | 17 |
| G6.U75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.3% | -27.3% | 2023-02-22 | 1.26 | 496 | 49% | +17.8% | -1.1% | 15% | 2% | 134 / 181 | 13.7 | 17 |
| G6.U75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +24.6% | -29.7% | 2023-02-24 | 1.17 | 503 | 46% | +13.6% | -2.4% | 12% | 0% | 124 / 164 | 12.6 | 17 |
| G6.U75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.3% | -31.4% | 2026-12-14 | 1.03 | 352 | 46% | +14.7% | -2.2% | 12% | 1% | 124 / 162 | 8.9 | 17 |
| G6.U75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.4% | -30.7% | 2016-02-09 | 1.05 | 352 | 46% | +14.7% | -2.2% | 12% | 1% | 124 / 162 | 8.9 | 17 |
| G6.U75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.0% | -34.2% | 2019-01-14 | 1.02 | 332 | 48% | +12.9% | -1.0% | 11% | 1% | 124 / 158 | 8.2 | 17 |
| G6.U75.G67 | month-end | Caution/Exit | drift | storm | +30.0% | -28.7% | 2025-04-07 | 1.27 | 438 | 48% | +20.2% | -0.9% | 14% | 2% | 151 / 197 | 13.1 | 17 |
| G6.U75.G67 | month-end | Caution/Exit | monthly EW | storm | +28.7% | -26.7% | 2023-02-22 | 1.28 | 438 | 48% | +20.2% | -0.9% | 14% | 2% | 151 / 197 | 13.1 | 17 |
| G6.U75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.1% | -30.8% | 2023-02-24 | 1.20 | 449 | 47% | +16.5% | -0.7% | 13% | 2% | 123 / 176 | 12.0 | 17 |
| G6.U75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.3% | -27.8% | 2018-12-24 | 1.26 | 438 | 48% | +20.2% | -0.9% | 14% | 2% | 151 / 197 | 13.1 | 17 |
| G6.U75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.6% | -34.9% | 2019-03-04 | 1.15 | 438 | 48% | +20.2% | -0.9% | 14% | 2% | 151 / 197 | 13.1 | 17 |
| G6.U75.G67 | month-end | Caution/Exit | monthly EW | trend half | +24.1% | -37.4% | 2008-10-23 | 1.15 | 438 | 48% | +20.2% | -0.9% | 14% | 2% | 151 / 197 | 13.1 | 17 |
| G6.U75.G67 | month-end | Caution/Exit | monthly EW | none | +25.4% | -62.7% | 2008-10-23 | 1.00 | 438 | 48% | +20.2% | -0.9% | 14% | 2% | 151 / 197 | 13.1 | 17 |
| G6.U100.G67 | daily | Caution/Exit | drift | storm | +23.9% | -38.4% | 2026-11-20 | 1.10 | 1002 | 36% | +7.4% | -3.1% | 7% | 0% | 50 / 92 | 14.0 | 21 |
| G6.U100.G67 | daily | Caution/Exit | monthly EW | storm | +23.6% | -35.7% | 2026-11-20 | 1.11 | 1002 | 36% | +7.4% | -3.1% | 7% | 0% | 50 / 92 | 14.0 | 21 |
| G6.U100.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.2% | -32.3% | 2026-11-20 | 1.11 | 879 | 38% | +7.8% | -2.7% | 7% | 0% | 66 / 100 | 13.4 | 21 |
| G6.U100.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.6% | -30.0% | 2023-03-13 | 1.19 | 543 | 45% | +13.1% | -2.2% | 12% | 1% | 104 / 147 | 12.2 | 21 |
| G6.U100.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.8% | -29.6% | 2023-03-13 | 1.22 | 543 | 45% | +13.1% | -2.2% | 12% | 1% | 104 / 147 | 12.2 | 21 |
| G6.U100.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -29.1% | 2023-03-13 | 1.12 | 483 | 43% | +11.3% | -3.0% | 11% | 1% | 105 / 147 | 11.0 | 21 |
| G6.U100.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.4% | -27.8% | 2023-02-24 | 1.22 | 455 | 50% | +17.8% | -0.2% | 15% | 1% | 133 / 178 | 12.5 | 21 |
| G6.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.4% | -27.4% | 2023-02-24 | 1.27 | 455 | 50% | +17.8% | -0.2% | 15% | 1% | 133 / 178 | 12.5 | 21 |
| G6.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +27.6% | -26.7% | 2023-03-13 | 1.27 | 455 | 51% | +18.0% | +0.6% | 14% | 1% | 133 / 178 | 12.5 | 21 |
| G6.U100.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.0% | -30.2% | 2026-11-20 | 1.10 | 424 | 46% | +12.9% | -2.0% | 13% | 1% | 123 / 166 | 10.9 | 21 |
| G6.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.9% | -27.4% | 2023-02-24 | 1.25 | 455 | 50% | +17.8% | -0.2% | 15% | 1% | 133 / 178 | 12.5 | 21 |
| G6.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.2% | -33.1% | 2019-03-06 | 1.12 | 455 | 50% | +17.8% | -0.2% | 15% | 1% | 133 / 178 | 12.5 | 21 |
| G6.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.8% | -34.0% | 2022-10-12 | 1.16 | 455 | 50% | +17.8% | -0.2% | 15% | 1% | 133 / 178 | 12.5 | 21 |
| G6.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.4% | -48.0% | 2009-10-30 | 1.05 | 455 | 50% | +17.8% | -0.2% | 15% | 1% | 133 / 178 | 12.5 | 21 |
| G6.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +31.1% | -24.4% | 2023-02-24 | 1.40 | 733 | 50% | +18.9% | -0.2% | 14% | 1% | 112 / 158 | 17.9 | 21 |
| G6.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +31.3% | -25.3% | 2025-04-07 | 1.40 | 733 | 51% | +18.4% | +0.3% | 14% | 1% | 112 / 158 | 17.9 | 21 |
| G6.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +37.1% | -29.9% | 2023-10-26 | 1.43 | 733 | 50% | +18.9% | -0.2% | 14% | 1% | 112 / 158 | 17.9 | 21 |
| G6.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +36.4% | -31.2% | 2023-10-26 | 1.41 | 733 | 51% | +18.4% | +0.3% | 14% | 1% | 112 / 158 | 17.9 | 21 |
| G6.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +26.8% | -28.8% | 2023-03-13 | 1.20 | 564 | 47% | +17.0% | -1.8% | 15% | 2% | 132 / 179 | 15.4 | 21 |
| G6.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.3% | -27.6% | 2023-03-13 | 1.24 | 564 | 47% | +17.0% | -1.8% | 15% | 2% | 132 / 179 | 15.4 | 21 |
| G6.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +24.0% | -29.7% | 2023-03-13 | 1.16 | 574 | 44% | +13.2% | -2.7% | 13% | 1% | 122 / 163 | 14.3 | 21 |
| G6.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +22.7% | -33.9% | 2026-12-14 | 0.98 | 422 | 45% | +13.7% | -2.2% | 12% | 1% | 120 / 162 | 10.6 | 21 |
| G6.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +22.8% | -31.5% | 2026-12-14 | 1.00 | 422 | 45% | +13.7% | -2.2% | 12% | 1% | 120 / 162 | 10.6 | 21 |
| G6.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +21.7% | -30.8% | 2026-12-17 | 0.97 | 395 | 47% | +12.2% | -1.8% | 12% | 1% | 125 / 160 | 9.8 | 21 |
| G6.U100.G67 | month-end | Caution/Exit | drift | storm | +28.2% | -28.8% | 2023-03-13 | 1.24 | 500 | 47% | +18.9% | -1.5% | 14% | 1% | 151 / 194 | 14.6 | 21 |
| G6.U100.G67 | month-end | Caution/Exit | monthly EW | storm | +27.0% | -27.2% | 2023-03-13 | 1.25 | 500 | 47% | +18.9% | -1.5% | 14% | 1% | 151 / 194 | 14.6 | 21 |
| G6.U100.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +25.5% | -31.9% | 2023-03-13 | 1.17 | 513 | 46% | +15.8% | -1.4% | 13% | 1% | 122 / 175 | 13.6 | 21 |
| G6.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.6% | -28.0% | 2018-12-24 | 1.23 | 500 | 47% | +18.9% | -1.5% | 14% | 1% | 151 / 194 | 14.6 | 21 |
| G6.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.9% | -34.4% | 2019-02-13 | 1.10 | 500 | 47% | +18.9% | -1.5% | 14% | 1% | 151 / 194 | 14.6 | 21 |
| G6.U100.G67 | month-end | Caution/Exit | monthly EW | trend half | +22.8% | -34.4% | 2022-06-14 | 1.13 | 500 | 47% | +18.9% | -1.5% | 14% | 1% | 151 / 194 | 14.6 | 21 |
| G6.U100.G67 | month-end | Caution/Exit | monthly EW | none | +24.7% | -52.2% | 2008-10-27 | 1.02 | 500 | 47% | +18.9% | -1.5% | 14% | 1% | 151 / 194 | 14.6 | 21 |
| G8.U75.G67 | daily | Caution/Exit | drift | storm | +26.0% | -36.0% | 2026-11-25 | 1.18 | 1010 | 36% | +7.9% | -2.9% | 7% | 0% | 51 / 95 | 14.3 | 21 |
| G8.U75.G67 | daily | Caution/Exit | monthly EW | storm | +25.9% | -32.8% | 2026-11-25 | 1.21 | 1010 | 36% | +7.9% | -2.9% | 7% | 0% | 51 / 95 | 14.3 | 21 |
| G8.U75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.3% | -29.0% | 2023-03-13 | 1.19 | 886 | 38% | +8.2% | -2.5% | 8% | 0% | 68 / 103 | 13.6 | 21 |
| G8.U75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +24.6% | -43.9% | 2020-03-12 | 1.11 | 572 | 43% | +13.0% | -2.8% | 12% | 1% | 99 / 145 | 12.5 | 21 |
| G8.U75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +24.9% | -43.5% | 2020-03-12 | 1.15 | 572 | 43% | +13.0% | -2.8% | 12% | 1% | 99 / 145 | 12.5 | 21 |
| G8.U75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +21.3% | -54.4% | 2020-04-09 | 1.00 | 510 | 41% | +11.2% | -3.8% | 12% | 0% | 99 / 143 | 11.1 | 21 |
| G8.U75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.4% | -26.6% | 2023-02-22 | 1.22 | 479 | 50% | +17.9% | -0.3% | 14% | 1% | 128 / 178 | 12.9 | 21 |
| G8.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.3% | -25.2% | 2023-02-22 | 1.26 | 479 | 50% | +17.9% | -0.3% | 14% | 1% | 128 / 178 | 12.9 | 21 |
| G8.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +26.9% | -26.4% | 2023-02-22 | 1.24 | 479 | 50% | +17.8% | -0.3% | 14% | 1% | 128 / 178 | 12.9 | 21 |
| G8.U75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.7% | -46.2% | 2019-11-20 | 1.05 | 441 | 46% | +13.2% | -2.2% | 12% | 0% | 119 / 166 | 11.2 | 21 |
| G8.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.9% | -27.5% | 2018-12-24 | 1.24 | 479 | 50% | +17.9% | -0.3% | 14% | 1% | 128 / 178 | 12.9 | 21 |
| G8.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.3% | -33.9% | 2019-03-06 | 1.12 | 479 | 50% | +17.9% | -0.3% | 14% | 1% | 128 / 178 | 12.9 | 21 |
| G8.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.1% | -36.6% | 2009-11-03 | 1.15 | 479 | 50% | +17.9% | -0.3% | 14% | 1% | 128 / 178 | 12.9 | 21 |
| G8.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.9% | -58.4% | 2009-11-03 | 1.05 | 479 | 50% | +17.9% | -0.3% | 14% | 1% | 128 / 178 | 12.9 | 21 |
| G8.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.7% | -25.1% | 2025-04-07 | 1.39 | 754 | 49% | +18.5% | -0.4% | 13% | 1% | 108 / 157 | 17.9 | 21 |
| G8.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.2% | -27.0% | 2025-04-07 | 1.37 | 754 | 50% | +18.0% | -0.3% | 13% | 1% | 108 / 157 | 17.9 | 21 |
| G8.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +36.9% | -27.4% | 2023-10-27 | 1.42 | 754 | 49% | +18.5% | -0.4% | 13% | 1% | 108 / 157 | 17.9 | 21 |
| G8.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +35.6% | -28.9% | 2023-10-27 | 1.38 | 754 | 50% | +18.0% | -0.3% | 13% | 1% | 108 / 157 | 17.9 | 21 |
| G8.U75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.3% | -27.2% | 2026-11-20 | 1.23 | 577 | 50% | +17.7% | -0.3% | 14% | 2% | 133 / 182 | 15.8 | 21 |
| G8.U75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.0% | -26.5% | 2018-12-24 | 1.26 | 577 | 50% | +17.7% | -0.3% | 14% | 2% | 133 / 182 | 15.8 | 21 |
| G8.U75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -25.9% | 2023-02-24 | 1.22 | 586 | 47% | +14.1% | -1.7% | 12% | 1% | 123 / 166 | 14.6 | 21 |
| G8.U75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.9% | -32.1% | 2026-12-14 | 1.07 | 433 | 48% | +14.5% | -1.4% | 11% | 1% | 124 / 164 | 10.6 | 21 |
| G8.U75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.2% | -28.1% | 2020-03-12 | 1.11 | 433 | 48% | +14.5% | -1.4% | 11% | 1% | 124 / 164 | 10.6 | 21 |
| G8.U75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.8% | -36.2% | 2019-01-14 | 1.06 | 408 | 49% | +12.8% | -0.6% | 12% | 1% | 122 / 161 | 10.0 | 21 |
| G8.U75.G67 | month-end | Caution/Exit | drift | storm | +28.9% | -27.8% | 2026-11-20 | 1.27 | 504 | 49% | +20.2% | -0.3% | 14% | 1% | 152 / 200 | 15.2 | 21 |
| G8.U75.G67 | month-end | Caution/Exit | monthly EW | storm | +28.3% | -25.7% | 2023-03-13 | 1.29 | 504 | 49% | +20.2% | -0.3% | 14% | 1% | 152 / 200 | 15.2 | 21 |
| G8.U75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.5% | -29.1% | 2018-11-20 | 1.24 | 513 | 49% | +17.1% | -0.5% | 13% | 1% | 124 / 180 | 14.0 | 21 |
| G8.U75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.8% | -27.7% | 2018-12-24 | 1.28 | 504 | 49% | +20.2% | -0.3% | 14% | 1% | 152 / 200 | 15.2 | 21 |
| G8.U75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.1% | -34.7% | 2019-03-06 | 1.16 | 504 | 49% | +20.2% | -0.3% | 14% | 1% | 152 / 200 | 15.2 | 21 |
| G8.U75.G67 | month-end | Caution/Exit | monthly EW | trend half | +23.4% | -37.4% | 2008-10-23 | 1.15 | 504 | 49% | +20.2% | -0.3% | 14% | 1% | 152 / 200 | 15.2 | 21 |
| G8.U75.G67 | month-end | Caution/Exit | monthly EW | none | +24.9% | -62.7% | 2008-10-23 | 1.00 | 504 | 49% | +20.2% | -0.3% | 14% | 1% | 152 / 200 | 15.2 | 21 |
| G5.U75.G67 | daily | Caution/Exit | drift | storm | +25.2% | -39.6% | 2026-11-20 | 1.10 | 772 | 35% | +7.8% | -3.2% | 8% | 0% | 47 / 93 | 11.0 | 15 |
| G5.U75.G67 | daily | Caution/Exit | monthly EW | storm | +24.9% | -36.4% | 2026-11-20 | 1.12 | 772 | 35% | +7.8% | -3.2% | 8% | 0% | 47 / 93 | 11.0 | 15 |
| G5.U75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +23.9% | -33.1% | 2026-11-20 | 1.09 | 679 | 38% | +8.1% | -2.7% | 8% | 0% | 64 / 101 | 10.4 | 15 |
| G5.U75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.4% | -39.3% | 2020-03-12 | 1.15 | 410 | 43% | +14.4% | -2.6% | 13% | 0% | 102 / 145 | 9.3 | 15 |
| G5.U75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.4% | -39.1% | 2020-03-12 | 1.18 | 410 | 43% | +14.4% | -2.6% | 13% | 0% | 102 / 145 | 9.3 | 15 |
| G5.U75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +21.9% | -46.1% | 2020-04-09 | 1.00 | 362 | 42% | +11.8% | -4.1% | 12% | 1% | 101 / 144 | 8.2 | 15 |
| G5.U75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +29.5% | -29.3% | 2023-02-22 | 1.22 | 342 | 50% | +20.0% | +0.1% | 15% | 1% | 134 / 179 | 9.5 | 15 |
| G5.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +29.2% | -28.9% | 2023-02-22 | 1.26 | 342 | 50% | +20.0% | +0.1% | 15% | 1% | 134 / 179 | 9.5 | 15 |
| G5.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +29.9% | -28.1% | 2023-02-22 | 1.29 | 342 | 51% | +20.4% | +0.6% | 15% | 1% | 134 / 179 | 9.5 | 15 |
| G5.U75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.8% | -32.9% | 2018-12-24 | 1.04 | 314 | 47% | +13.9% | -2.2% | 13% | 1% | 121 / 166 | 8.2 | 15 |
| G5.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +25.8% | -29.2% | 2018-12-24 | 1.25 | 342 | 50% | +20.0% | +0.1% | 15% | 1% | 134 / 179 | 9.5 | 15 |
| G5.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +22.2% | -35.6% | 2019-03-27 | 1.15 | 342 | 50% | +20.0% | +0.1% | 15% | 1% | 134 / 179 | 9.5 | 15 |
| G5.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +24.2% | -38.4% | 2009-10-30 | 1.14 | 342 | 50% | +20.0% | +0.1% | 15% | 1% | 134 / 179 | 9.5 | 15 |
| G5.U75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +24.6% | -61.6% | 2009-10-30 | 1.00 | 342 | 50% | +20.0% | +0.1% | 15% | 1% | 134 / 179 | 9.5 | 15 |
| G5.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +31.8% | -26.4% | 2018-12-24 | 1.37 | 603 | 49% | +20.1% | -0.2% | 14% | 0% | 106 / 154 | 14.4 | 15 |
| G5.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +32.6% | -27.8% | 2025-04-07 | 1.40 | 603 | 50% | +19.6% | +0.0% | 14% | 0% | 106 / 154 | 14.4 | 15 |
| G5.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +36.6% | -28.2% | 2010-05-20 | 1.40 | 603 | 49% | +20.1% | -0.2% | 14% | 0% | 106 / 154 | 14.4 | 15 |
| G5.U75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +36.9% | -27.8% | 2025-04-07 | 1.41 | 603 | 50% | +19.6% | +0.0% | 14% | 0% | 106 / 154 | 14.4 | 15 |
| G5.U75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +28.5% | -28.9% | 2025-04-07 | 1.22 | 440 | 48% | +18.9% | -1.4% | 16% | 1% | 134 / 183 | 12.3 | 15 |
| G5.U75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.9% | -27.4% | 2018-12-24 | 1.25 | 440 | 48% | +18.9% | -1.4% | 16% | 1% | 134 / 183 | 12.3 | 15 |
| G5.U75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.0% | -29.0% | 2023-02-24 | 1.17 | 445 | 47% | +14.5% | -2.0% | 13% | 0% | 126 / 167 | 11.4 | 15 |
| G5.U75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +26.0% | -30.8% | 2026-12-14 | 1.04 | 320 | 45% | +15.6% | -2.5% | 12% | 1% | 118 / 164 | 8.2 | 15 |
| G5.U75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +26.2% | -30.7% | 2016-02-09 | 1.06 | 320 | 45% | +15.6% | -2.5% | 12% | 1% | 118 / 164 | 8.2 | 15 |
| G5.U75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.4% | -34.4% | 2019-01-14 | 1.02 | 304 | 48% | +13.5% | -1.1% | 12% | 1% | 120 / 160 | 7.7 | 15 |
| G5.U75.G67 | month-end | Caution/Exit | drift | storm | +30.2% | -30.4% | 2025-04-07 | 1.26 | 388 | 48% | +21.5% | -0.9% | 15% | 2% | 152 / 200 | 11.7 | 15 |
| G5.U75.G67 | month-end | Caution/Exit | monthly EW | storm | +28.8% | -28.4% | 2025-04-07 | 1.27 | 388 | 48% | +21.5% | -0.9% | 15% | 2% | 152 / 200 | 11.7 | 15 |
| G5.U75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +26.5% | -30.0% | 2023-02-24 | 1.17 | 401 | 46% | +16.9% | -1.2% | 14% | 2% | 123 / 178 | 10.8 | 15 |
| G5.U75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +25.3% | -28.8% | 2018-12-24 | 1.25 | 388 | 48% | +21.5% | -0.9% | 15% | 2% | 152 / 200 | 11.7 | 15 |
| G5.U75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +21.5% | -36.3% | 2019-03-04 | 1.13 | 388 | 48% | +21.5% | -0.9% | 15% | 2% | 152 / 200 | 11.7 | 15 |
| G5.U75.G67 | month-end | Caution/Exit | monthly EW | trend half | +24.2% | -37.5% | 2008-10-23 | 1.14 | 388 | 48% | +21.5% | -0.9% | 15% | 2% | 152 / 200 | 11.7 | 15 |
| G5.U75.G67 | month-end | Caution/Exit | monthly EW | none | +25.6% | -62.9% | 2008-10-23 | 1.00 | 388 | 48% | +21.5% | -0.9% | 15% | 2% | 152 / 200 | 11.7 | 15 |
| G4.G67 | daily | Caution/Exit | drift | storm | +21.0% | -36.8% | 2026-11-20 | 0.99 | 1056 | 38% | +7.6% | -2.7% | 7% | 0% | 57 / 96 | 15.4 | 22 |
| G4.G67 | daily | Caution/Exit | monthly EW | storm | +20.6% | -35.2% | 2023-03-13 | 1.01 | 1056 | 38% | +7.6% | -2.7% | 7% | 0% | 57 / 96 | 15.4 | 22 |
| G4.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +20.6% | -35.8% | 2023-03-13 | 1.01 | 928 | 40% | +7.9% | -2.4% | 7% | 0% | 75 / 104 | 14.7 | 22 |
| G4.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.3% | -35.3% | 2023-03-13 | 1.20 | 599 | 45% | +12.9% | -1.8% | 11% | 0% | 106 / 144 | 13.3 | 22 |
| G4.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +25.6% | -35.3% | 2023-03-13 | 1.22 | 599 | 45% | +12.9% | -1.8% | 11% | 0% | 106 / 144 | 13.3 | 22 |
| G4.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +20.7% | -35.1% | 2023-03-13 | 1.04 | 531 | 45% | +10.3% | -2.2% | 10% | 1% | 106 / 144 | 11.9 | 22 |
| G4.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +25.3% | -34.7% | 2023-03-13 | 1.16 | 500 | 49% | +16.2% | -0.4% | 14% | 1% | 132 / 175 | 13.5 | 22 |
| G4.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +24.7% | -34.2% | 2023-03-13 | 1.19 | 500 | 49% | +16.2% | -0.4% | 14% | 1% | 132 / 175 | 13.5 | 22 |
| G4.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +25.0% | -35.0% | 2023-03-13 | 1.20 | 500 | 50% | +16.3% | +0.0% | 14% | 1% | 132 / 175 | 13.5 | 22 |
| G4.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +20.4% | -38.2% | 2023-02-27 | 1.02 | 462 | 48% | +12.0% | -0.9% | 12% | 1% | 126 / 166 | 12.0 | 22 |
| G4.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.3% | -33.9% | 2023-02-24 | 1.21 | 500 | 49% | +16.2% | -0.4% | 14% | 1% | 132 / 175 | 13.5 | 22 |
| G4.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.5% | -37.6% | 2019-02-26 | 1.13 | 500 | 49% | +16.2% | -0.4% | 14% | 1% | 132 / 175 | 13.5 | 22 |
| G4.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +22.1% | -36.7% | 2022-10-12 | 1.15 | 500 | 49% | +16.2% | -0.4% | 14% | 1% | 132 / 175 | 13.5 | 22 |
| G4.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +23.3% | -46.5% | 2022-10-12 | 1.02 | 500 | 49% | +16.2% | -0.4% | 14% | 1% | 132 / 175 | 13.5 | 22 |
| G4.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +29.8% | -29.4% | 2011-11-25 | 1.39 | 789 | 49% | +17.8% | -0.2% | 13% | 1% | 118 / 158 | 19.2 | 22 |
| G4.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +30.0% | -28.6% | 2023-03-13 | 1.39 | 789 | 51% | +17.4% | +0.1% | 14% | 1% | 118 / 158 | 19.2 | 22 |
| G4.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +35.8% | -30.3% | 2010-05-25 | 1.43 | 789 | 49% | +17.8% | -0.2% | 13% | 1% | 118 / 158 | 19.2 | 22 |
| G4.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +35.3% | -29.8% | 2010-05-20 | 1.41 | 789 | 51% | +17.4% | +0.1% | 14% | 1% | 118 / 158 | 19.2 | 22 |
| G4.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +25.0% | -33.1% | 2023-03-13 | 1.16 | 626 | 48% | +15.4% | -1.3% | 13% | 2% | 134 / 177 | 16.9 | 22 |
| G4.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +24.4% | -32.0% | 2023-03-13 | 1.19 | 626 | 48% | +15.4% | -1.3% | 13% | 2% | 134 / 177 | 16.9 | 22 |
| G4.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +21.6% | -34.5% | 2023-03-13 | 1.08 | 625 | 46% | +12.6% | -2.0% | 12% | 1% | 129 / 166 | 15.7 | 22 |
| G4.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +22.1% | -34.9% | 2016-02-09 | 0.97 | 462 | 46% | +13.8% | -1.6% | 11% | 1% | 122 / 163 | 11.7 | 22 |
| G4.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +21.6% | -35.7% | 2016-02-09 | 0.97 | 462 | 46% | +13.8% | -1.6% | 11% | 1% | 122 / 163 | 11.7 | 22 |
| G4.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +19.8% | -34.4% | 2016-02-09 | 0.91 | 439 | 48% | +12.0% | -0.9% | 10% | 1% | 125 / 160 | 10.9 | 22 |
| G4.G67 | month-end | Caution/Exit | drift | storm | +25.5% | -31.2% | 2023-03-13 | 1.17 | 546 | 49% | +17.8% | -0.7% | 13% | 2% | 152 / 198 | 16.3 | 22 |
| G4.G67 | month-end | Caution/Exit | monthly EW | storm | +24.7% | -29.6% | 2023-03-13 | 1.20 | 546 | 49% | +17.8% | -0.7% | 13% | 2% | 152 / 198 | 16.3 | 22 |
| G4.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -35.2% | 2023-03-13 | 1.12 | 555 | 48% | +15.3% | -0.8% | 12% | 2% | 123 / 180 | 15.1 | 22 |
| G4.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +22.0% | -29.6% | 2018-12-24 | 1.20 | 546 | 49% | +17.8% | -0.7% | 13% | 2% | 152 / 198 | 16.3 | 22 |
| G4.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.9% | -35.6% | 2019-02-13 | 1.10 | 546 | 49% | +17.8% | -0.7% | 13% | 2% | 152 / 198 | 16.3 | 22 |
| G4.G67 | month-end | Caution/Exit | monthly EW | trend half | +20.5% | -35.1% | 2022-06-14 | 1.07 | 546 | 49% | +17.8% | -0.7% | 13% | 2% | 152 / 198 | 16.3 | 22 |
| G4.G67 | month-end | Caution/Exit | monthly EW | none | +21.2% | -57.7% | 2008-10-27 | 0.93 | 546 | 49% | +17.8% | -0.7% | 13% | 2% | 152 / 198 | 16.3 | 22 |
| S&P 500 | | | | | +8.7% | -53.9% | 2009-03-09 | 0.52 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | G6.Q75.G67 | G6.U75.G67 | G6.U100.G67 | G8.U75.G67 | G5.U75.G67 | G4.G67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -7.8% | +0.0% | -38.5% |
| 2009 | +26.3% | +23.2% | +8.4% | +8.0% | +6.2% | +8.4% | +18.2% | +23.5% |
| 2010 | +27.3% | +29.7% | +49.8% | +48.7% | +56.2% | +42.3% | +29.5% | +12.8% |
| 2011 | -4.5% | -7.1% | -0.5% | -0.9% | +2.5% | -2.4% | -17.0% | -0.0% |
| 2012 | +25.6% | +15.4% | +19.6% | +21.9% | +19.8% | +27.7% | +37.2% | +13.4% |
| 2013 | +42.0% | +43.9% | +49.0% | +51.1% | +45.9% | +51.3% | +48.0% | +29.6% |
| 2014 | +10.9% | +21.2% | +24.4% | +26.1% | +25.9% | +31.6% | +12.5% | +11.4% |
| 2015 | +18.6% | +20.8% | +18.3% | +18.3% | +22.4% | +19.4% | +19.8% | -0.7% |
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
| 2026 | +2.2% | +9.4% | +14.6% | +7.0% | +10.3% | +20.2% | +14.1% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | G6.Q75.G67 | G6.U75.G67 | G6.U100.G67 | G8.U75.G67 | G5.U75.G67 | G4.G67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -5.1% | -4.5% | -4.6% | -5.1% | -6.5% | -5.3% | -3.6% | -38.5% |
| 2009 | +25.3% | +33.1% | +20.1% | +21.8% | +24.6% | +16.4% | +25.2% | +23.5% |
| 2010 | +33.4% | +36.5% | +49.6% | +50.2% | +53.3% | +48.9% | +23.2% | +12.8% |
| 2011 | -1.2% | +11.7% | +9.3% | +13.9% | +10.5% | +12.4% | +6.9% | -0.0% |
| 2012 | +24.8% | +10.2% | +21.9% | +21.4% | +17.3% | +22.6% | +16.9% | +13.4% |
| 2013 | +46.2% | +47.6% | +51.3% | +53.1% | +49.8% | +50.6% | +48.8% | +29.6% |
| 2014 | +15.5% | +15.0% | +17.2% | +18.2% | +18.7% | +23.0% | +20.2% | +11.4% |
| 2015 | +20.7% | +18.1% | +15.9% | +16.6% | +18.9% | +15.2% | +20.8% | -0.7% |
| 2016 | +2.9% | +0.6% | +12.4% | +8.8% | +15.3% | +12.8% | +10.6% | +9.5% |
| 2017 | +52.2% | +66.5% | +71.8% | +72.2% | +69.0% | +72.3% | +68.7% | +19.4% |
| 2018 | +1.2% | +7.3% | +27.7% | +20.1% | +27.0% | +24.7% | +11.6% | -6.2% |
| 2019 | +57.8% | +60.0% | +57.3% | +54.6% | +56.1% | +56.2% | +65.2% | +28.9% |
| 2020 | +69.8% | +95.1% | +110.2% | +92.3% | +98.0% | +116.7% | +89.3% | +16.3% |
| 2021 | +32.1% | +34.6% | +41.3% | +39.0% | +43.9% | +30.3% | +21.6% | +26.9% |
| 2022 | -16.3% | -18.5% | -18.2% | -17.7% | -17.4% | -18.5% | -18.9% | -19.4% |
| 2023 | +18.3% | +24.6% | +41.2% | +35.4% | +36.6% | +41.5% | +32.0% | +24.2% |
| 2024 | +40.3% | +46.2% | +50.4% | +48.5% | +47.8% | +57.1% | +50.9% | +23.3% |
| 2025 | +27.7% | +17.8% | +18.6% | +22.0% | +26.4% | +19.8% | +24.0% | +16.4% |
| 2026 | +9.8% | +6.4% | +8.3% | -1.2% | -0.5% | +9.6% | +4.5% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | G6.Q75.G67 | G6.U75.G67 | G6.U100.G67 | G8.U75.G67 | G5.U75.G67 | G4.G67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -7.8% | +0.0% | -38.5% |
| 2009 | +26.0% | +23.0% | +9.0% | +8.5% | +6.0% | +9.0% | +18.2% | +23.5% |
| 2010 | +27.4% | +29.1% | +49.3% | +48.1% | +56.3% | +42.3% | +28.8% | +12.8% |
| 2011 | -4.5% | -6.3% | -0.5% | -0.7% | +1.3% | -2.2% | -16.9% | -0.0% |
| 2012 | +25.6% | +15.0% | +19.8% | +21.5% | +19.3% | +27.2% | +38.6% | +13.4% |
| 2013 | +44.0% | +45.7% | +50.1% | +51.5% | +47.0% | +52.5% | +51.6% | +29.6% |
| 2014 | +14.5% | +30.0% | +35.8% | +35.0% | +35.3% | +43.7% | +21.3% | +11.4% |
| 2015 | +19.6% | +23.5% | +20.9% | +20.6% | +24.1% | +22.4% | +21.8% | -0.7% |
| 2016 | +2.8% | -1.8% | +7.1% | +6.3% | +4.6% | +10.1% | +7.7% | +9.5% |
| 2017 | +61.0% | +82.1% | +77.6% | +78.7% | +69.7% | +78.4% | +71.9% | +19.4% |
| 2018 | +2.1% | +5.5% | +24.9% | +19.5% | +25.8% | +17.3% | +9.5% | -6.2% |
| 2019 | +48.3% | +46.4% | +42.7% | +52.8% | +33.1% | +39.8% | +53.1% | +28.9% |
| 2020 | +60.8% | +104.0% | +134.1% | +121.3% | +111.0% | +155.5% | +123.2% | +16.3% |
| 2021 | +34.0% | +32.8% | +43.2% | +36.8% | +52.7% | +35.7% | +25.6% | +26.9% |
| 2022 | -16.7% | -17.9% | -20.0% | -18.2% | -16.7% | -20.0% | -22.5% | -19.4% |
| 2023 | +19.2% | +25.0% | +35.7% | +30.5% | +32.0% | +41.1% | +30.7% | +24.2% |
| 2024 | +37.2% | +45.0% | +49.5% | +45.2% | +51.7% | +55.9% | +46.0% | +23.3% |
| 2025 | +23.2% | +17.1% | +22.8% | +26.6% | +21.5% | +20.7% | +25.4% | +16.4% |
| 2026 | +1.3% | +9.4% | +14.5% | +5.9% | +9.5% | +20.5% | +13.9% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +17.6% | +60.8% | +95.7% | +18.4% | +57.2% |  | +49.9% |
| G15.Q75.G67 | daily | monthly EW | storm | +17.9% | +60.5% | +93.2% | +19.4% | +56.0% |  | +49.4% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +20.0% | +63.0% | +107.5% | +18.0% | +48.0% |  | +51.3% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +20.2% | +63.4% | +104.3% | +18.5% | +47.7% |  | +50.8% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +21.6% | +59.3% | +98.9% | +20.1% | +46.9% |  | +49.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +21.9% | +59.8% | +96.0% | +21.6% | +46.5% |  | +49.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +16.2% | +58.2% | +93.4% | +21.9% | +45.8% |  | +47.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +22.8% | +63.0% | +96.4% | +22.5% | +44.7% |  | +49.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +22.8% | +63.5% | +99.6% | +21.5% | +45.1% |  | +50.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +20.4% | +58.1% | +99.9% | +18.1% | +43.6% |  | +48.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +22.0% | +58.8% | +104.5% | +22.8% | +47.2% |  | +51.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +21.3% | +63.1% | +116.2% | +20.8% | +49.0% |  | +54.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +21.3% | +61.6% | +111.7% | +20.4% | +47.2% |  | +52.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +21.7% | +67.1% | +114.1% | +18.7% | +45.6% |  | +53.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +20.7% | +40.9% | +76.1% | +18.8% | +32.7% |  | +37.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +19.4% | +23.9% | +57.9% | +16.1% | +19.8% |  | +27.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +22.8% | +45.4% | +88.2% | +24.0% | +36.6% |  | +43.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +25.6% | +69.8% | +123.1% | +33.3% | +55.1% |  | +61.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +15.9% | +31.0% | +61.4% | +16.2% | +26.2% |  | +30.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +17.7% | +36.4% | +76.2% | +23.6% | +24.6% |  | +35.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +18.9% | +31.0% | +58.9% | +18.0% | +26.2% |  | +30.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +21.9% | +35.6% | +75.4% | +16.3% | +30.9% |  | +36.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +46.8% | +100.8% | +149.6% | +18.3% | +74.7% |  | +78.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +33.4% | +74.5% | +113.7% | +20.7% | +55.4% |  | +59.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +26.6% | +73.5% | +111.9% | +18.1% | +48.6% |  | +55.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +21.9% | +64.4% | +87.4% | +21.6% | +45.7% |  | +48.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +21.9% | +67.7% | +98.7% | +21.6% | +51.6% |  | +52.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +21.9% | +99.6% | +137.5% | +21.6% | +68.6% |  | +69.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +21.9% | +70.8% | +109.9% | +21.6% | +58.0% |  | +56.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +21.9% | +103.2% | +150.3% | +21.6% | +75.5% |  | +74.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +21.9% | +104.5% | +156.6% | +21.6% | +76.5% |  | +76.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +21.9% | +67.3% | +111.6% | +21.6% | +48.3% |  | +54.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +21.9% | +97.2% | +143.4% | +21.6% | +61.9% |  | +69.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +21.9% | +99.2% | +157.9% | +21.6% | +65.0% |  | +73.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +21.9% | +102.5% | +162.9% | +21.6% | +68.3% |  | +75.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +34.6% | +59.8% | +96.0% | +25.9% | +46.5% |  | +52.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +34.6% | +100.8% | +149.6% | +25.9% | +74.7% |  | +77.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +21.9% | +100.8% | +149.6% | +21.6% | +74.7% |  | +73.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +46.8% | +59.8% | +96.0% | +18.3% | +46.5% |  | +53.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +46.8% | +59.8% | +96.0% | +41.9% | +46.5% |  | +58.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +18.3% | +59.8% | +96.0% | +14.9% | +46.5% |  | +47.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +46.8% | +59.8% | +96.0% | +18.3% | +46.5% |  | +53.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +46.8% | +59.8% | +96.0% | +40.0% | +46.5% |  | +57.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +43.1% | +59.8% | +96.0% | +22.5% | +46.5% |  | +53.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +43.1% | +100.8% | +149.6% | +22.5% | +74.7% |  | +78.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +43.1% | +100.8% | +149.6% | +46.8% | +74.7% |  | +83.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +18.2% | +100.8% | +149.6% | +21.3% | +74.7% |  | +72.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +43.1% | +100.8% | +149.6% | +22.5% | +74.7% |  | +78.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +43.1% | +100.8% | +149.6% | +44.8% | +74.7% |  | +82.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +39.1% | +63.7% | +111.7% | +44.6% | +74.7% |  | +66.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +42.0% | +73.0% | +132.8% | +44.8% | +74.7% |  | +73.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +44.2% | +81.9% | +140.8% | +44.8% | +74.7% |  | +77.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +45.6% | +89.9% | +146.8% | +44.8% | +74.7% |  | +80.4% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +24.5% | +57.7% | +98.9% | +19.3% | +60.3% |  | +52.1% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +24.8% | +57.7% | +95.6% | +21.0% | +57.4% |  | +51.3% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +28.6% | +67.5% | +123.3% | +31.9% | +67.2% |  | +63.7% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +50.5% | +95.8% | +151.9% | +37.8% | +86.9% |  | +84.6% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +21.8% | +53.5% | +104.5% | +15.5% | +58.3% |  | +50.7% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +22.1% | +53.2% | +102.2% | +16.1% | +55.8% |  | +49.9% |
| G15.Q75.G67 | month-end | drift | storm | +20.9% | +66.2% | +114.8% | +17.8% | +56.7% |  | +55.3% |
| G15.Q75.G67 | month-end | monthly EW | storm | +21.1% | +66.3% | +109.2% | +19.2% | +53.5% |  | +53.9% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +20.2% | +44.8% | +81.1% | +15.9% | +39.5% |  | +40.3% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +19.3% | +25.6% | +56.3% | +12.6% | +26.4% |  | +28.0% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +18.1% | +48.3% | +93.4% | +22.5% | +43.8% |  | +45.2% |
| G15.Q75.G67 | month-end | monthly EW | none | +16.6% | +74.2% | +137.8% | +30.4% | +63.1% |  | +64.4% |
| G6.Q75.G67 | daily | drift | storm | +26.6% | +66.4% | +141.1% | +22.0% | +41.3% |  | +59.5% |
| G6.Q75.G67 | daily | monthly EW | storm | +26.5% | +69.5% | +133.7% | +22.6% | +40.4% |  | +58.6% |
| G6.Q75.G67 | daily, 3-day confirmation | drift | storm | +19.0% | +61.5% | +155.1% | +20.9% | +40.8% |  | +59.5% |
| G6.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +19.2% | +64.0% | +149.3% | +20.1% | +40.1% |  | +58.5% |
| G6.Q75.G67 | daily, 5-day confirmation | drift | storm | +19.8% | +58.3% | +151.8% | +26.0% | +38.3% |  | +58.8% |
| G6.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +19.9% | +60.7% | +143.8% | +26.5% | +38.0% |  | +57.8% |
| G6.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +18.4% | +58.2% | +140.4% | +27.3% | +37.3% |  | +56.3% |
| G6.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +19.2% | +39.8% | +115.1% | +24.3% | +24.8% |  | +44.6% |
| G6.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +18.4% | +21.1% | +89.3% | +22.1% | +12.6% |  | +32.7% |
| G6.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +19.2% | +44.5% | +129.8% | +32.1% | +28.5% |  | +50.8% |
| G6.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +19.9% | +71.4% | +177.2% | +39.3% | +46.1% |  | +70.8% |
| G6.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +28.4% | +61.0% | +136.6% | +24.4% | +46.8% |  | +59.4% |
| G6.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +28.5% | +62.4% | +128.6% | +26.0% | +45.5% |  | +58.2% |
| G6.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +21.5% | +53.4% | +157.5% | +6.7% | +54.7% |  | +58.7% |
| G6.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +21.9% | +56.3% | +153.1% | +6.4% | +55.3% |  | +58.6% |
| G6.Q75.G67 | month-end | drift | storm | +27.1% | +68.6% | +156.4% | +24.3% | +45.7% |  | +64.4% |
| G6.Q75.G67 | month-end | monthly EW | storm | +26.8% | +71.2% | +144.8% | +25.6% | +43.0% |  | +62.3% |
| G6.Q75.G67 | month-end | monthly EW | storm + trend half | +27.2% | +47.4% | +107.4% | +23.6% | +30.2% |  | +47.2% |
| G6.Q75.G67 | month-end | monthly EW | storm + trend out | +27.6% | +26.5% | +75.0% | +21.6% | +18.3% |  | +33.8% |
| G6.Q75.G67 | month-end | monthly EW | trend half | +27.2% | +51.7% | +119.3% | +32.1% | +34.1% |  | +52.9% |
| G6.Q75.G67 | month-end | monthly EW | none | +26.8% | +80.9% | +172.7% | +38.2% | +51.6% |  | +74.0% |
| G6.U75.G67 | daily | drift | storm | +27.1% | +51.3% | +167.2% | +36.5% | +44.4% |  | +65.3% |
| G6.U75.G67 | daily | monthly EW | storm | +26.7% | +52.0% | +161.9% | +37.2% | +44.0% |  | +64.4% |
| G6.U75.G67 | daily, 3-day confirmation | drift | storm | +9.3% | +16.0% | +185.8% | +32.0% | +40.4% |  | +56.7% |
| G6.U75.G67 | daily, 3-day confirmation | monthly EW | storm | +8.7% | +16.4% | +178.5% | +29.9% | +39.7% |  | +54.6% |
| G6.U75.G67 | daily, 5-day confirmation | drift | storm | +2.5% | +51.7% | +181.0% | +36.7% | +39.9% |  | +62.3% |
| G6.U75.G67 | daily, 5-day confirmation | monthly EW | storm | +2.1% | +53.7% | +175.3% | +36.8% | +40.1% |  | +61.6% |
| G6.U75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +0.9% | +56.3% | +165.4% | +38.9% | +39.1% |  | +60.1% |
| G6.U75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +2.1% | +34.9% | +135.0% | +34.1% | +27.6% |  | +46.7% |
| G6.U75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +2.1% | +18.1% | +99.8% | +31.3% | +15.9% |  | +33.4% |
| G6.U75.G67 | daily, 5-day confirmation | monthly EW | trend half | +2.1% | +38.9% | +147.1% | +46.0% | +30.7% |  | +53.0% |
| G6.U75.G67 | daily, 5-day confirmation | monthly EW | none | +2.1% | +62.3% | +203.0% | +55.9% | +46.9% |  | +74.0% |
| G6.U75.G67 | daily, 5-day confirmation, list join | drift | storm | +14.5% | +55.5% | +143.4% | +40.0% | +49.3% |  | +60.5% |
| G6.U75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +14.0% | +56.9% | +137.0% | +42.0% | +47.9% |  | +59.6% |
| G6.U75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +24.2% | +44.0% | +174.1% | +20.3% | +47.0% |  | +61.9% |
| G6.U75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +23.7% | +45.0% | +170.3% | +19.4% | +46.4% |  | +60.9% |
| G6.U75.G67 | month-end | drift | storm | +12.4% | +66.3% | +160.9% | +40.3% | +46.4% |  | +65.2% |
| G6.U75.G67 | month-end | monthly EW | storm | +11.7% | +67.0% | +150.8% | +42.7% | +43.2% |  | +63.1% |
| G6.U75.G67 | month-end | monthly EW | storm + trend half | +11.7% | +46.0% | +110.0% | +40.8% | +30.7% |  | +47.8% |
| G6.U75.G67 | month-end | monthly EW | storm + trend out | +11.7% | +27.2% | +75.0% | +38.8% | +19.1% |  | +34.3% |
| G6.U75.G67 | month-end | monthly EW | trend half | +11.7% | +49.9% | +123.0% | +54.0% | +34.7% |  | +54.6% |
| G6.U75.G67 | month-end | monthly EW | none | +11.7% | +75.6% | +181.7% | +59.8% | +51.8% |  | +76.1% |
| G6.U100.G67 | daily | drift | storm | +18.4% | +61.2% | +164.0% | +30.7% | +41.2% |  | +63.1% |
| G6.U100.G67 | daily | monthly EW | storm | +18.2% | +61.7% | +158.9% | +31.6% | +41.8% |  | +62.4% |
| G6.U100.G67 | daily, 3-day confirmation | drift | storm | +5.2% | +49.1% | +184.3% | +24.7% | +39.1% |  | +60.5% |
| G6.U100.G67 | daily, 3-day confirmation | monthly EW | storm | +4.7% | +49.0% | +180.5% | +23.6% | +39.5% |  | +59.5% |
| G6.U100.G67 | daily, 5-day confirmation | drift | storm | +2.5% | +63.6% | +167.2% | +31.6% | +37.5% |  | +60.4% |
| G6.U100.G67 | daily, 5-day confirmation | monthly EW | storm | +2.1% | +65.9% | +160.4% | +31.8% | +38.3% |  | +59.7% |
| G6.U100.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +0.9% | +65.2% | +149.0% | +33.4% | +38.1% |  | +57.3% |
| G6.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +2.1% | +45.7% | +119.1% | +28.4% | +26.2% |  | +44.3% |
| G6.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +2.1% | +27.5% | +83.4% | +24.9% | +14.8% |  | +30.5% |
| G6.U100.G67 | daily, 5-day confirmation | monthly EW | trend half | +2.1% | +50.0% | +128.8% | +36.5% | +30.0% |  | +49.5% |
| G6.U100.G67 | daily, 5-day confirmation | monthly EW | none | +2.1% | +75.3% | +182.9% | +45.4% | +46.7% |  | +70.5% |
| G6.U100.G67 | daily, 5-day confirmation, list join | drift | storm | +14.5% | +63.5% | +140.1% | +34.8% | +43.1% |  | +59.2% |
| G6.U100.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +14.0% | +64.7% | +133.2% | +36.8% | +42.2% |  | +58.2% |
| G6.U100.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +12.9% | +56.3% | +164.1% | +13.8% | +42.4% |  | +57.9% |
| G6.U100.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +12.8% | +56.7% | +160.9% | +13.7% | +42.6% |  | +57.3% |
| G6.U100.G67 | month-end | drift | storm | +13.8% | +64.8% | +145.9% | +34.6% | +40.2% |  | +59.9% |
| G6.U100.G67 | month-end | monthly EW | storm | +13.2% | +65.2% | +134.7% | +36.8% | +37.9% |  | +57.6% |
| G6.U100.G67 | month-end | monthly EW | storm + trend half | +13.2% | +44.7% | +98.5% | +33.0% | +26.7% |  | +43.2% |
| G6.U100.G67 | month-end | monthly EW | storm + trend out | +13.2% | +26.3% | +67.2% | +29.1% | +16.2% |  | +30.4% |
| G6.U100.G67 | month-end | monthly EW | trend half | +13.2% | +48.5% | +109.6% | +42.6% | +30.4% |  | +48.9% |
| G6.U100.G67 | month-end | monthly EW | none | +13.2% | +73.7% | +160.6% | +49.9% | +46.0% |  | +68.7% |
| G8.U75.G67 | daily | drift | storm | +37.9% | +48.3% | +146.6% | +37.7% | +45.0% |  | +63.1% |
| G8.U75.G67 | daily | monthly EW | storm | +37.9% | +49.5% | +142.0% | +38.1% | +44.8% |  | +62.5% |
| G8.U75.G67 | daily, 3-day confirmation | drift | storm | +6.0% | +7.5% | +164.8% | +29.6% | +38.5% |  | +49.3% |
| G8.U75.G67 | daily, 3-day confirmation | monthly EW | storm | +5.8% | +8.0% | +161.5% | +28.1% | +38.5% |  | +48.4% |
| G8.U75.G67 | daily, 5-day confirmation | drift | storm | -0.0% | +43.0% | +154.4% | +33.0% | +39.7% |  | +54.0% |
| G8.U75.G67 | daily, 5-day confirmation | monthly EW | storm | +0.3% | +44.9% | +150.8% | +32.9% | +40.4% |  | +53.8% |
| G8.U75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | -2.2% | +47.8% | +139.0% | +33.5% | +39.8% |  | +51.6% |
| G8.U75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +0.3% | +26.5% | +116.7% | +29.7% | +27.4% |  | +40.1% |
| G8.U75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +0.3% | +9.9% | +86.4% | +26.5% | +15.2% |  | +27.6% |
| G8.U75.G67 | daily, 5-day confirmation | monthly EW | trend half | +0.3% | +30.6% | +129.1% | +34.1% | +30.9% |  | +45.0% |
| G8.U75.G67 | daily, 5-day confirmation | monthly EW | none | +0.3% | +54.0% | +179.0% | +44.7% | +48.0% |  | +65.2% |
| G8.U75.G67 | daily, 5-day confirmation, list join | drift | storm | +15.8% | +49.0% | +131.5% | +37.3% | +49.8% |  | +56.7% |
| G8.U75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +15.6% | +50.5% | +126.2% | +38.6% | +49.2% |  | +56.0% |
| G8.U75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +16.4% | +38.8% | +168.3% | +23.2% | +43.6% |  | +58.1% |
| G8.U75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +16.0% | +39.3% | +167.0% | +22.7% | +43.2% |  | +57.7% |
| G8.U75.G67 | month-end | drift | storm | +15.8% | +65.1% | +144.4% | +36.9% | +45.4% |  | +61.5% |
| G8.U75.G67 | month-end | monthly EW | storm | +15.5% | +66.1% | +135.0% | +38.0% | +43.5% |  | +59.6% |
| G8.U75.G67 | month-end | monthly EW | storm + trend half | +15.5% | +44.5% | +99.7% | +34.7% | +31.0% |  | +45.1% |
| G8.U75.G67 | month-end | monthly EW | storm + trend out | +15.5% | +25.1% | +68.9% | +31.4% | +19.3% |  | +32.0% |
| G8.U75.G67 | month-end | monthly EW | trend half | +15.5% | +48.4% | +114.2% | +42.7% | +35.2% |  | +51.2% |
| G8.U75.G67 | month-end | monthly EW | none | +15.5% | +74.9% | +169.2% | +48.9% | +52.8% |  | +72.3% |
| G5.U75.G67 | daily | drift | storm | +23.4% | +50.9% | +189.4% | +34.7% | +47.1% |  | +69.1% |
| G5.U75.G67 | daily | monthly EW | storm | +23.4% | +51.5% | +185.7% | +35.1% | +46.6% |  | +68.5% |
| G5.U75.G67 | daily, 3-day confirmation | drift | storm | +9.3% | +15.1% | +220.7% | +35.0% | +45.5% |  | +65.1% |
| G5.U75.G67 | daily, 3-day confirmation | monthly EW | storm | +8.7% | +15.2% | +216.1% | +33.2% | +44.6% |  | +63.6% |
| G5.U75.G67 | daily, 5-day confirmation | drift | storm | +2.5% | +48.3% | +210.1% | +42.1% | +43.8% |  | +69.4% |
| G5.U75.G67 | daily, 5-day confirmation | monthly EW | storm | +2.1% | +49.7% | +206.5% | +42.2% | +43.8% |  | +68.9% |
| G5.U75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +0.9% | +50.8% | +192.8% | +43.1% | +43.6% |  | +66.2% |
| G5.U75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +2.1% | +31.2% | +152.1% | +39.1% | +31.5% |  | +51.2% |
| G5.U75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +2.1% | +14.7% | +106.2% | +35.9% | +19.8% |  | +35.8% |
| G5.U75.G67 | daily, 5-day confirmation | monthly EW | trend half | +2.1% | +34.8% | +165.1% | +51.6% | +34.4% |  | +57.6% |
| G5.U75.G67 | daily, 5-day confirmation | monthly EW | none | +2.1% | +57.5% | +237.3% | +62.3% | +50.1% |  | +81.9% |
| G5.U75.G67 | daily, 5-day confirmation, list join | drift | storm | +11.1% | +53.0% | +158.9% | +40.9% | +50.4% |  | +62.9% |
| G5.U75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +10.9% | +54.8% | +154.2% | +43.2% | +49.4% |  | +62.5% |
| G5.U75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +20.2% | +48.9% | +197.8% | +22.9% | +46.0% |  | +67.2% |
| G5.U75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +20.2% | +50.2% | +195.6% | +21.6% | +45.2% |  | +66.6% |
| G5.U75.G67 | month-end | drift | storm | +8.3% | +65.2% | +167.9% | +40.5% | +49.1% |  | +66.2% |
| G5.U75.G67 | month-end | monthly EW | storm | +7.9% | +66.1% | +156.9% | +42.5% | +47.2% |  | +64.1% |
| G5.U75.G67 | month-end | monthly EW | storm + trend half | +7.9% | +45.1% | +114.0% | +39.3% | +34.5% |  | +48.2% |
| G5.U75.G67 | month-end | monthly EW | storm + trend out | +7.9% | +26.3% | +77.5% | +36.1% | +22.6% |  | +34.1% |
| G5.U75.G67 | month-end | monthly EW | trend half | +7.9% | +49.1% | +127.3% | +52.4% | +38.7% |  | +55.1% |
| G5.U75.G67 | month-end | monthly EW | none | +7.9% | +74.9% | +188.5% | +59.7% | +56.4% |  | +77.5% |
| G4.G67 | daily | drift | storm | +20.0% | +63.9% | +169.1% | +27.3% | +38.2% |  | +63.7% |
| G4.G67 | daily | monthly EW | storm | +19.9% | +67.2% | +164.5% | +27.4% | +38.0% |  | +63.4% |
| G4.G67 | daily, 3-day confirmation | drift | storm | +15.8% | +63.0% | +210.9% | +26.7% | +42.2% |  | +71.7% |
| G4.G67 | daily, 3-day confirmation | monthly EW | storm | +15.9% | +65.0% | +208.1% | +25.2% | +41.2% |  | +71.1% |
| G4.G67 | daily, 5-day confirmation | drift | storm | +17.2% | +63.7% | +184.7% | +31.8% | +42.0% |  | +67.9% |
| G4.G67 | daily, 5-day confirmation | monthly EW | storm | +17.1% | +66.0% | +176.9% | +31.6% | +42.2% |  | +66.8% |
| G4.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +14.7% | +65.1% | +167.6% | +32.1% | +42.6% |  | +64.4% |
| G4.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +16.4% | +48.2% | +129.7% | +28.0% | +29.9% |  | +50.4% |
| G4.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +15.6% | +31.8% | +89.5% | +24.5% | +18.3% |  | +35.9% |
| G4.G67 | daily, 5-day confirmation | monthly EW | trend half | +16.4% | +51.8% | +141.8% | +33.6% | +33.5% |  | +55.4% |
| G4.G67 | daily, 5-day confirmation | monthly EW | none | +17.1% | +73.7% | +205.6% | +41.5% | +50.1% |  | +77.6% |
| G4.G67 | daily, 5-day confirmation, list join | drift | storm | +25.1% | +61.8% | +155.6% | +29.8% | +45.4% |  | +63.5% |
| G4.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +24.9% | +63.9% | +150.3% | +31.0% | +45.3% |  | +63.1% |
| G4.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +16.5% | +73.2% | +187.3% | +16.8% | +34.0% |  | +65.6% |
| G4.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +16.5% | +75.7% | +186.1% | +16.0% | +33.8% |  | +65.6% |
| G4.G67 | month-end | drift | storm | +21.2% | +74.7% | +143.3% | +31.6% | +46.4% |  | +63.4% |
| G4.G67 | month-end | monthly EW | storm | +20.8% | +77.5% | +134.4% | +33.0% | +46.6% |  | +62.5% |
| G4.G67 | month-end | monthly EW | storm + trend half | +21.1% | +55.3% | +97.2% | +29.5% | +34.7% |  | +47.6% |
| G4.G67 | month-end | monthly EW | storm + trend out | +21.5% | +35.4% | +65.2% | +26.0% | +23.4% |  | +34.3% |
| G4.G67 | month-end | monthly EW | trend half | +21.1% | +59.9% | +108.2% | +37.2% | +38.7% |  | +53.0% |
| G4.G67 | month-end | monthly EW | none | +20.8% | +87.7% | +159.9% | +42.6% | +55.5% |  | +73.3% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -4.4% | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm [executed one close later] | -7.2% | -27.2% | -20.6% | -24.3% | -24.6% | -21.0% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -4.4% | -27.8% | -21.4% | -21.2% | -20.7% | -19.4% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -4.4% | -28.1% | -21.3% | -20.8% | -20.5% | -19.4% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -4.4% | -24.2% | -21.5% | -21.7% | -21.9% | -21.4% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -4.4% | -25.6% | -21.5% | -23.2% | -23.1% | -23.9% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -4.4% | -27.3% | -21.9% | -24.8% | -22.9% | -27.9% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -4.4% | -28.6% | -21.9% | -24.3% | -22.8% | -22.3% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -4.4% | -28.3% | -21.6% | -24.3% | -23.2% | -22.3% |
| G15.Q75.G67 | storm + trend half | -2.2% | -27.6% | -16.5% | -22.9% | -19.0% | -19.8% |
| G15.Q75.G67 | storm + trend out | 0.0% | -28.7% | -11.5% | -22.9% | -15.5% | -17.7% |
| G15.Q75.G67 | trend half | -27.0% | -29.5% | -23.3% | -30.9% | -19.9% | -19.8% |
| G15.Q75.G67 | none | -47.7% | -30.9% | -34.1% | -38.4% | -24.2% | -21.8% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -4.4% | -20.9% | -13.2% | -21.8% | -15.7% | -15.3% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -4.4% | -22.2% | -15.9% | -22.9% | -17.9% | -19.2% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -11.1% | -20.9% | -13.2% | -27.7% | -15.7% | -15.3% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -4.4% | -25.6% | -18.9% | -18.0% | -17.9% | -14.9% |
| G15.Q75.G67 | storm, V-shape 2x all | -4.4% | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -4.4% | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -4.4% | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm + V 1x all | -4.4% | -27.1% | -21.0% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm + V 2x top-quartile | -4.4% | -27.1% | -21.0% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm + V 2x all | -4.4% | -27.1% | -21.3% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm + V 3x top-quartile | -4.4% | -27.1% | -21.0% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -4.4% | -27.1% | -21.3% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm + V stop-sized all | -4.4% | -27.1% | -21.3% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -4.4% | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm + V 2x all, index exit | -4.4% | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -4.4% | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -4.4% | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -4.4% | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -4.4% | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm, 2x in V windows | -4.4% | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -4.4% | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -4.4% | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -4.4% | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -4.4% | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -4.4% | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -4.4% | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -4.4% | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -4.4% | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -4.4% | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -4.4% | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -4.4% | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | -4.4% | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | -4.4% | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | -4.4% | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | -4.4% | -27.1% | -21.4% | -22.9% | -22.5% | -21.8% |
| G6.Q75.G67 | storm | -4.4% | -25.0% | -23.5% | -23.4% | -23.8% | -24.4% |
| G6.Q75.G67 | storm [executed one close later] | -7.2% | -27.4% | -21.9% | -24.1% | -25.7% | -22.9% |
| G6.Q75.G67 | storm + trend half | -2.2% | -27.5% | -18.7% | -23.4% | -20.1% | -21.8% |
| G6.Q75.G67 | storm + trend out | 0.0% | -30.7% | -13.7% | -23.4% | -16.4% | -19.5% |
| G6.Q75.G67 | trend half | -25.2% | -28.8% | -24.5% | -33.8% | -21.0% | -21.8% |
| G6.Q75.G67 | none | -45.5% | -27.6% | -34.6% | -43.3% | -25.5% | -24.4% |
| G6.U75.G67 | storm | -4.4% | -22.4% | -20.5% | -24.8% | -21.7% | -24.3% |
| G6.U75.G67 | storm [executed one close later] | -7.2% | -23.6% | -18.8% | -25.2% | -24.0% | -22.9% |
| G6.U75.G67 | storm + trend half | -2.2% | -26.8% | -17.3% | -24.8% | -17.9% | -21.6% |
| G6.U75.G67 | storm + trend out | 0.0% | -31.7% | -14.2% | -24.8% | -14.0% | -20.8% |
| G6.U75.G67 | trend half | -36.0% | -27.9% | -23.7% | -32.3% | -18.9% | -21.6% |
| G6.U75.G67 | none | -60.6% | -24.8% | -32.7% | -42.8% | -23.8% | -24.3% |
| G6.U100.G67 | storm | -4.4% | -22.4% | -21.8% | -23.2% | -20.6% | -24.5% |
| G6.U100.G67 | storm [executed one close later] | -7.2% | -23.6% | -20.0% | -23.5% | -22.6% | -23.1% |
| G6.U100.G67 | storm + trend half | -2.2% | -26.8% | -17.9% | -23.2% | -17.2% | -21.8% |
| G6.U100.G67 | storm + trend out | 0.0% | -31.7% | -14.0% | -23.2% | -13.7% | -19.5% |
| G6.U100.G67 | trend half | -25.2% | -27.9% | -22.8% | -33.6% | -18.1% | -21.8% |
| G6.U100.G67 | none | -45.5% | -24.8% | -31.2% | -43.2% | -22.5% | -24.5% |
| G8.U75.G67 | storm | -4.4% | -24.2% | -21.8% | -23.0% | -22.0% | -22.7% |
| G8.U75.G67 | storm [executed one close later] | -7.2% | -25.4% | -20.1% | -24.9% | -24.1% | -21.5% |
| G8.U75.G67 | storm + trend half | -2.2% | -27.5% | -18.6% | -23.0% | -18.3% | -20.5% |
| G8.U75.G67 | storm + trend out | 0.0% | -31.6% | -15.5% | -23.0% | -14.7% | -18.5% |
| G8.U75.G67 | trend half | -32.4% | -28.8% | -24.8% | -28.6% | -19.3% | -20.5% |
| G8.U75.G67 | none | -55.7% | -26.8% | -33.6% | -31.3% | -23.8% | -22.7% |
| G5.U75.G67 | storm | -7.8% | -26.2% | -21.1% | -25.6% | -22.0% | -25.1% |
| G5.U75.G67 | storm [executed one close later] | -6.7% | -25.9% | -19.3% | -26.0% | -23.9% | -23.4% |
| G5.U75.G67 | storm + trend half | -3.9% | -29.2% | -17.7% | -25.6% | -17.3% | -22.4% |
| G5.U75.G67 | storm + trend out | 0.0% | -33.0% | -14.5% | -25.6% | -12.6% | -22.1% |
| G5.U75.G67 | trend half | -35.4% | -30.1% | -24.3% | -33.1% | -18.6% | -22.4% |
| G5.U75.G67 | none | -59.7% | -28.3% | -33.6% | -43.4% | -24.4% | -25.1% |
| G4.G67 | storm | 0.0% | -26.3% | -25.1% | -29.4% | -22.5% | -23.7% |
| G4.G67 | storm [executed one close later] | 0.0% | -26.8% | -23.8% | -30.7% | -24.0% | -22.0% |
| G4.G67 | storm + trend half | 0.0% | -30.5% | -19.8% | -29.4% | -18.6% | -21.0% |
| G4.G67 | storm + trend out | 0.0% | -35.5% | -14.5% | -29.4% | -14.6% | -20.6% |
| G4.G67 | trend half | -20.4% | -31.5% | -25.5% | -36.5% | -19.4% | -21.0% |
| G4.G67 | none | -37.3% | -28.5% | -35.8% | -46.3% | -24.1% | -23.7% |
| exposure: storm (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.11 | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.52 | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.13 | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.16 | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -48.8% | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +45.0% | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.9% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 71; median capture 24%, median share of time held 34%, median round trips 6, median re-buy price vs the previous exit +27.0% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 4 | 20% | +14479% | +219% | 23% | -76% | -8% | +118% | +13% |
| CSU.TO | 2009-05-08 → 2025-07-23 | 16.2 | 9 | 56% | +14338% | +1525% | 56% | -30% | +1% | +227% | +18% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| TDG | 2008-01-03 → 2025-08-21 | 17.6 | 6 | 22% | +7782% | +59% | 11% | -63% | -13% | +127% | +28% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 5 | 27% | +6125% | +56% | 11% | -48% | -16% | +67% | +35% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 5 | 15% | +5064% | +74% | 14% | -38% | -11% | +38% | +194% |
| MELI | 2010-04-19 → 2025-08-14 | 15.3 | 16 | 37% | +4761% | -1% | -0% | -69% | -28% | +37% | +23% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 13 | 46% | +4031% | +310% | 38% | -53% | -11% | +82% | +20% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 11 | 33% | +3999% | +20% | 5% | -59% | -27% | +45% | +16% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 6 | 35% | +3634% | +145% | 25% | -66% | -15% | +120% | +53% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 10 | 33% | +3268% | +114% | 22% | -64% | -17% | +97% | +19% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 4 | 49% | +2985% | +523% | 53% | -46% | -9% | +240% | +27% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 12 | 30% | +2740% | -32% | -11% | -54% | -18% | +42% | +20% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 8 | 22% | +2436% | +49% | 12% | -66% | -22% | +67% | +22% |
| 6857.T | 2019-04-24 → 2026-11-18 | 7.6 | 4 | 36% | +2374% | +331% | 46% | -55% | -9% | +120% | +86% |
| NFLX | 2011-01-05 → 2022-01-05 | 11.0 | 7 | 34% | +2110% | +134% | 27% | -82% | -19% | +136% | +35% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 2 | 15% | +2059% | -11% | -4% | -73% | -34% | +34% | +2335% |
| DPLM.L | 2010-11-18 → 2026-11-19 | 16.0 | 16 | 44% | +1904% | +18% | 5% | -48% | -19% | +25% | +16% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 48% | +1826% | +69% | 18% | -51% | -19% | +83% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 7% | +1825% | -11% | -4% | -61% | -5% | -0% | +54% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 48% | +1819% | +98% | 23% | -77% | -15% | +71% | +22% |
| SIKA.SW | 2009-07-31 → 2024-07-05 | 14.9 | 4 | 25% | +1734% | +204% | 38% | -52% | -7% | +95% | +16% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| HEI | 2011-12-02 → 2026-03-10 | 14.3 | 6 | 14% | +1625% | +1% | 0% | -58% | -13% | +23% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 57% | +1578% | +245% | 44% | -51% | -14% | +112% | +12% |
| SHOP.TO | 2017-08-25 → 2026-12-31 | 9.3 | 9 | 31% | +1550% | +0% | 0% | -85% | -23% | +22% | +21% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 33% | +1506% | +90% | 23% | -33% | -7% | +76% | +9% |
| FPH.NZ | 2009-08-05 → 2021-02-05 | 11.5 | 3 | 18% | +1484% | +107% | 26% | -36% | -11% | +117% | +287% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 78; median capture 29%, median share of time held 37%, median round trips 7, median re-buy price vs the previous exit +20.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -53% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 5 | 21% | +14479% | +245% | 25% | -76% | -8% | +118% | +31% |
| CSU.TO | 2009-05-08 → 2025-07-23 | 16.2 | 13 | 74% | +14338% | +2410% | 65% | -30% | -19% | +227% | +14% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| TDG | 2008-01-03 → 2025-08-21 | 17.6 | 9 | 36% | +7782% | +102% | 16% | -63% | -13% | +127% | +30% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 5 | 27% | +6125% | +56% | 11% | -48% | -16% | +67% | +35% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 11 | 35% | +5064% | +199% | 28% | -38% | -11% | +43% | +15% |
| MELI | 2010-04-19 → 2025-08-14 | 15.3 | 19 | 43% | +4761% | -2% | -0% | -69% | -28% | +37% | +17% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 16 | 54% | +4031% | +367% | 41% | -53% | -11% | +82% | +18% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 13 | 35% | +3999% | -9% | -3% | -59% | -27% | +45% | +16% |
| BKNG | 2008-05-30 → 2025-10-02 | 17.3 | 15 | 41% | +3990% | +159% | 26% | -66% | -22% | +67% | +19% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 7 | 42% | +3634% | +194% | 30% | -66% | -15% | +120% | +30% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 10 | 33% | +3268% | +114% | 22% | -64% | -17% | +97% | +19% |
| FIX | 2020-10-13 → 2026-08-07 | 5.8 | 5 | 57% | +2985% | +723% | 61% | -46% | -9% | +240% | +24% |
| PANW | 2014-02-07 → 2026-11-12 | 12.8 | 12 | 47% | +2844% | +98% | 20% | -48% | -23% | +105% | +25% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 13 | 32% | +2740% | -27% | -9% | -54% | -18% | +42% | +18% |
| 6857.T | 2019-04-24 → 2026-11-18 | 7.6 | 4 | 36% | +2374% | +331% | 46% | -55% | -9% | +120% | +86% |
| MPWR | 2015-11-03 → 2026-07-22 | 10.7 | 9 | 63% | +2341% | +432% | 52% | -52% | -19% | +122% | +21% |
| NFLX | 2011-01-05 → 2022-01-05 | 11.0 | 7 | 34% | +2110% | +134% | 27% | -82% | -19% | +136% | +35% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 2 | 15% | +2059% | -11% | -4% | -73% | -34% | +34% | +2335% |
| DPLM.L | 2010-11-18 → 2026-11-19 | 16.0 | 18 | 53% | +1904% | +30% | 9% | -48% | -19% | +25% | +16% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 48% | +1826% | +69% | 18% | -51% | -19% | +83% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 7% | +1825% | -11% | -4% | -61% | -5% | -0% | +54% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 48% | +1819% | +98% | 23% | -77% | -15% | +71% | +22% |
| HEI | 2011-12-02 → 2026-12-31 | 15.1 | 11 | 45% | +1784% | +274% | 45% | -58% | -14% | +147% | +14% |
| KLAC | 2017-12-22 → 2026-07-30 | 8.6 | 11 | 58% | +1771% | +154% | 32% | -44% | -15% | +109% | +18% |
| SIKA.SW | 2009-07-31 → 2024-10-21 | 15.2 | 6 | 26% | +1758% | +152% | 32% | -52% | -12% | +95% | +16% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 57% | +1578% | +245% | 44% | -51% | -14% | +112% | +12% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 84; median capture 39%, median share of time held 48%, median round trips 4, median re-buy price vs the previous exit +51.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -12%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 5 | 45% | +14479% | +2990% | 69% | -76% | -8% | +770% | +30% |
| CSU.TO | 2009-05-08 → 2025-10-31 | 16.5 | 5 | 83% | +10608% | +4684% | 83% | -34% | +1% | +2176% | +24% |
| TDG | 2008-01-03 → 2025-11-28 | 17.9 | 6 | 51% | +8125% | +414% | 37% | -63% | -11% | +157% | +75% |
| AVGO | 2014-10-20 → 2026-12-31 | 12.2 | 2 | 46% | +6530% | +619% | 47% | -48% | +129% | +214% | +822% |
| NFLX | 2010-02-03 → 2022-01-05 | 11.9 | 4 | 76% | +6313% | +997% | 58% | -82% | -11% | +638% | +26% |
| 2382.HK | 2012-03-02 → 2022-03-31 | 10.1 | 3 | 78% | +5239% | +1516% | 70% | -64% | -44% | +773% | +90% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 5 | 44% | +5064% | +446% | 43% | -38% | +27% | +66% | +81% |
| REGN | 2009-07-29 → 2024-10-09 | 15.2 | 9 | 43% | +4630% | +167% | 25% | -54% | -18% | +354% | +30% |
| MELI | 2010-04-19 → 2025-11-28 | 15.6 | 11 | 71% | +4241% | +535% | 49% | -69% | -13% | +325% | +19% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 64% | +4069% | +1113% | 67% | -52% | -27% | +574% | +100% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 7 | 60% | +4031% | +1253% | 70% | -53% | -7% | +771% | +15% |
| AXON | 2013-08-20 → 2026-05-29 | 12.8 | 7 | 63% | +4028% | +100% | 19% | -60% | -48% | +114% | +60% |
| NVDA | 2017-05-16 → 2026-12-31 | 9.6 | 3 | 72% | +3894% | +245% | 34% | -66% | -2% | +210% | +243% |
| BKNG | 2008-05-30 → 2026-01-30 | 17.7 | 4 | 46% | +3679% | +770% | 60% | -66% | -22% | +755% | +22% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 5 | 66% | +3268% | +876% | 65% | -64% | -17% | +365% | +22% |
| SMCI | 2012-01-19 → 2025-10-29 | 13.8 | 4 | 37% | +3046% | +366% | 45% | -85% | -5% | +158% | +42% |
| NVMI.TA | 2016-05-11 → 2026-12-31 | 10.6 | 3 | 64% | +2405% | +117% | 24% | -54% | -9% | +139% | +241% |
| CPRT | 2009-08-18 → 2025-03-05 | 15.5 | 3 | 39% | +2380% | +386% | 49% | -44% | -5% | +334% | +158% |
| 6857.T | 2019-04-24 → 2026-12-31 | 7.7 | 3 | 64% | +2326% | +776% | 68% | -55% | +44% | +178% | +88% |
| BEAN.SW | 2010-06-03 → 2026-11-30 | 16.5 | 3 | 26% | +2237% | +108% | 23% | -48% | -14% | +66% | +267% |
| KLAC | 2012-08-30 → 2024-09-18 | 12.1 | 3 | 42% | +2231% | +250% | 40% | -40% | -7% | +299% | +165% |
| RMS.PA | 2009-09-14 → 2025-07-23 | 15.9 | 14 | 65% | +2134% | +218% | 37% | -46% | -13% | +78% | +15% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 2 | 63% | +1997% | +621% | 65% | -53% | -9% | +694% | +191% |
| DPLM.L | 2010-11-18 → 2026-12-31 | 16.1 | 13 | 52% | +1991% | +90% | 21% | -48% | -24% | +131% | +17% |
| ODFL | 2012-05-25 → 2023-12-12 | 11.5 | 2 | 38% | +1906% | +166% | 33% | -38% | +23% | +117% | +654% |
| URI | 2012-12-24 → 2026-02-27 | 13.2 | 3 | 47% | +1833% | +167% | 33% | -64% | -10% | +122% | +170% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 9 | 59% | +1819% | +230% | 40% | -77% | -15% | +153% | +16% |
| SIKA.SW | 2009-07-31 → 2024-07-05 | 14.9 | 5 | 37% | +1734% | +129% | 28% | -52% | -7% | +67% | +26% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 10 | 68% | +1668% | +513% | 63% | -70% | -9% | +189% | +16% |
| PANW | 2014-02-07 → 2025-11-26 | 11.8 | 7 | 76% | +1591% | +387% | 56% | -48% | -23% | +204% | +26% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 80; median capture 37%, median share of time held 47%, median round trips 4, median re-buy price vs the previous exit +39.0% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -12%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 4 | 27% | +14479% | +343% | 30% | -76% | -8% | +203% | +64% |
| CSU.TO | 2009-05-08 → 2025-10-31 | 16.5 | 5 | 83% | +10608% | +4684% | 83% | -34% | +1% | +2176% | +24% |
| TDG | 2008-01-03 → 2025-11-28 | 17.9 | 5 | 29% | +8125% | +82% | 14% | -63% | -10% | +157% | +166% |
| AVGO | 2014-10-20 → 2026-12-31 | 12.2 | 2 | 42% | +6530% | +380% | 37% | -48% | +53% | +214% | +1282% |
| NFLX | 2010-02-03 → 2022-01-05 | 11.9 | 4 | 76% | +6313% | +997% | 58% | -82% | -11% | +638% | +26% |
| 2382.HK | 2012-03-02 → 2022-03-31 | 10.1 | 3 | 78% | +5239% | +1516% | 70% | -64% | -44% | +773% | +90% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 5 | 35% | +5064% | +242% | 31% | -38% | -11% | +66% | +88% |
| MELI | 2010-04-19 → 2025-11-28 | 15.6 | 11 | 71% | +4241% | +535% | 49% | -69% | -13% | +325% | +19% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 63% | +4069% | +937% | 63% | -52% | -27% | +406% | +25% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 7 | 60% | +4031% | +1253% | 70% | -53% | -7% | +771% | +15% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 5 | 66% | +3268% | +876% | 65% | -64% | -17% | +365% | +22% |
| BKNG | 2008-05-30 → 2025-03-14 | 16.8 | 4 | 43% | +3256% | +673% | 58% | -66% | -22% | +755% | +22% |
| SMCI | 2012-01-19 → 2025-10-29 | 13.8 | 4 | 37% | +3046% | +366% | 45% | -85% | -5% | +158% | +42% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 8 | 40% | +2740% | +42% | 10% | -54% | -18% | +170% | +20% |
| NVDA | 2017-12-27 → 2026-12-31 | 9.0 | 3 | 65% | +2664% | +133% | 26% | -66% | -21% | +179% | +250% |
| AXON | 2014-01-14 → 2026-05-29 | 12.4 | 8 | 56% | +2383% | -38% | -15% | -60% | -48% | +114% | +67% |
| 6857.T | 2019-04-24 → 2026-12-31 | 7.7 | 3 | 38% | +2326% | +373% | 49% | -55% | +44% | +118% | +131% |
| FIX | 2020-10-13 → 2026-12-31 | 6.2 | 2 | 63% | +1997% | +621% | 65% | -53% | -9% | +694% | +191% |
| DPLM.L | 2010-11-18 → 2026-12-31 | 16.1 | 13 | 52% | +1991% | +90% | 21% | -48% | -24% | +131% | +17% |
| ODFL | 2012-10-19 → 2023-12-12 | 11.1 | 2 | 36% | +1840% | +157% | 32% | -38% | +23% | +110% | +654% |
| BEAN.SW | 2010-08-09 → 2026-11-30 | 16.3 | 3 | 18% | +1833% | +84% | 21% | -48% | -14% | +47% | +250% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 9 | 51% | +1819% | +162% | 33% | -77% | -15% | +153% | +16% |
| RMS.PA | 2010-08-13 → 2025-07-23 | 14.9 | 14 | 61% | +1769% | +229% | 41% | -46% | -13% | +78% | +12% |
| SIKA.SW | 2009-07-31 → 2024-07-05 | 14.9 | 4 | 29% | +1734% | +168% | 34% | -52% | -7% | +95% | +16% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 12 | 61% | +1668% | +434% | 58% | -70% | -9% | +142% | +15% |
| FTNT | 2010-11-23 → 2023-11-30 | 13.0 | 11 | 61% | +1572% | +243% | 44% | -51% | -14% | +77% | +15% |
| SHOP.TO | 2017-08-25 → 2026-12-31 | 9.3 | 4 | 67% | +1550% | +241% | 44% | -85% | -8% | +114% | +31% |
| FTAI | 2019-11-05 → 2026-11-30 | 7.1 | 2 | 32% | +1523% | -28% | -12% | -73% | -34% | +9% | +2151% |
| URI | 2012-12-24 → 2024-12-31 | 12.0 | 7 | 26% | +1503% | +78% | 21% | -64% | -10% | +55% | +16% |
| NOW | 2014-01-14 → 2025-10-31 | 11.8 | 6 | 76% | +1495% | +576% | 69% | -51% | -14% | +502% | +14% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 75; median capture 26%, median share of time held 37%, median round trips 6, median re-buy price vs the previous exit +29.4% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 4 | 25% | +14479% | +423% | 33% | -76% | -8% | +257% | +39% |
| CSU.TO | 2009-05-08 → 2025-07-23 | 16.2 | 7 | 59% | +14338% | +2386% | 65% | -30% | +1% | +1001% | +16% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 57% | +9097% | +1129% | 55% | -64% | -11% | +382% | +35% |
| TDG | 2008-01-03 → 2025-08-21 | 17.6 | 6 | 22% | +7782% | +59% | 11% | -63% | -13% | +127% | +28% |
| NFLX | 2010-02-03 → 2022-01-05 | 11.9 | 7 | 50% | +6313% | +135% | 21% | -82% | -28% | +130% | +37% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 3 | 31% | +6125% | +162% | 23% | -48% | -12% | +234% | +853% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 6 | 20% | +5064% | +139% | 22% | -38% | -11% | +38% | +14% |
| MELI | 2010-04-19 → 2025-08-14 | 15.3 | 16 | 42% | +4761% | +31% | 7% | -69% | -27% | +75% | +23% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 9 | 52% | +4031% | +754% | 58% | -53% | -7% | +146% | +20% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 10 | 41% | +3999% | +84% | 16% | -59% | -27% | +45% | +8% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 6 | 47% | +3634% | +48% | 11% | -66% | -27% | +125% | +50% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 10 | 37% | +3268% | +98% | 19% | -64% | -17% | +139% | +20% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 35% | +2740% | +32% | 8% | -54% | -18% | +109% | +14% |
| FIX | 2020-10-13 → 2026-08-31 | 5.9 | 3 | 55% | +2715% | +665% | 61% | -46% | -9% | +210% | +109% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 33% | +2436% | +397% | 50% | -66% | -22% | +425% | +22% |
| 6857.T | 2019-04-24 → 2026-12-31 | 7.7 | 4 | 37% | +2326% | +323% | 45% | -55% | -11% | +120% | +86% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 22% | +2059% | -36% | -14% | -73% | -34% | +34% | +1100% |
| DPLM.L | 2010-11-18 → 2026-11-19 | 16.0 | 16 | 45% | +1904% | +13% | 4% | -48% | -19% | +25% | +17% |
| ODFL | 2012-10-19 → 2023-12-12 | 11.1 | 3 | 29% | +1840% | +129% | 28% | -38% | -3% | +136% | +298% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 13 | 57% | +1826% | +152% | 31% | -51% | -19% | +104% | +20% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 48% | +1819% | +98% | 23% | -77% | -15% | +71% | +22% |
| SIKA.SW | 2009-07-31 → 2024-07-05 | 14.9 | 4 | 25% | +1734% | +204% | 38% | -52% | -7% | +95% | +16% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| HEI | 2011-12-02 → 2026-03-10 | 14.3 | 6 | 14% | +1625% | +1% | 0% | -58% | -13% | +23% | +25% |
| TSLA | 2014-02-13 → 2022-10-31 | 8.7 | 3 | 33% | +1610% | +4% | 1% | -61% | -5% | +13% | +507% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +274% | 47% | -51% | -14% | +128% | +12% |
| XYZ | 2016-12-13 → 2021-10-05 | 4.8 | 3 | 62% | +1577% | +106% | 26% | -62% | -45% | +340% | +274% |
| SHOP.TO | 2017-08-25 → 2026-12-31 | 9.3 | 6 | 50% | +1550% | +827% | 79% | -85% | -23% | +680% | +18% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 34% | +1506% | +84% | 22% | -33% | -7% | +76% | +9% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 75; median capture 28%, median share of time held 36%, median round trips 6, median re-buy price vs the previous exit +30.5% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 4 | 24% | +14479% | +447% | 34% | -76% | -8% | +274% | +32% |
| CSU.TO | 2009-05-08 → 2025-07-23 | 16.2 | 7 | 59% | +14338% | +2386% | 65% | -30% | +1% | +1001% | +16% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 56% | +9097% | +1146% | 56% | -64% | -11% | +389% | +35% |
| TDG | 2008-01-03 → 2025-08-21 | 17.6 | 6 | 22% | +7782% | +59% | 11% | -63% | -13% | +127% | +28% |
| NFLX | 2010-02-03 → 2022-01-05 | 11.9 | 7 | 49% | +6313% | +385% | 38% | -82% | -28% | +173% | +37% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 3 | 31% | +6125% | +162% | 23% | -48% | -12% | +234% | +853% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 6 | 20% | +5064% | +139% | 22% | -38% | -11% | +38% | +14% |
| MELI | 2010-04-19 → 2025-08-14 | 15.3 | 16 | 42% | +4761% | +31% | 7% | -69% | -27% | +75% | +23% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 9 | 52% | +4031% | +754% | 58% | -53% | -7% | +146% | +20% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 10 | 40% | +3999% | +29% | 7% | -59% | -27% | +45% | +8% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 6 | 45% | +3634% | +91% | 18% | -66% | -15% | +125% | +50% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 10 | 37% | +3268% | +98% | 19% | -64% | -17% | +139% | +20% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 22% | +3042% | +665% | 59% | -72% | +27% | +158% | +125% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 35% | +2740% | +32% | 8% | -54% | -18% | +109% | +14% |
| FIX | 2020-10-13 → 2026-08-31 | 5.9 | 3 | 55% | +2715% | +665% | 61% | -46% | -9% | +210% | +109% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 33% | +2436% | +397% | 50% | -66% | -22% | +425% | +22% |
| 6857.T | 2019-04-24 → 2026-11-20 | 7.6 | 4 | 36% | +2104% | +284% | 44% | -55% | -19% | +120% | +86% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| DPLM.L | 2010-11-18 → 2026-11-19 | 16.0 | 16 | 45% | +1904% | +13% | 4% | -48% | -19% | +25% | +17% |
| ODFL | 2012-10-19 → 2023-12-12 | 11.1 | 3 | 29% | +1840% | +129% | 28% | -38% | -3% | +136% | +298% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 13 | 57% | +1826% | +152% | 31% | -51% | -19% | +104% | +20% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 10 | 48% | +1819% | +98% | 23% | -77% | -15% | +71% | +22% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 29% | +1738% | +12% | 4% | -61% | -5% | +13% | +507% |
| SIKA.SW | 2009-07-31 → 2024-07-05 | 14.9 | 4 | 25% | +1734% | +204% | 38% | -52% | -7% | +95% | +16% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| HEI | 2011-12-02 → 2026-03-10 | 14.3 | 6 | 14% | +1625% | +1% | 0% | -58% | -13% | +23% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +274% | 47% | -51% | -14% | +128% | +12% |
| XYZ | 2016-12-13 → 2021-10-05 | 4.8 | 4 | 55% | +1577% | +62% | 17% | -62% | -45% | +317% | +32% |
| SHOP.TO | 2017-08-25 → 2026-12-31 | 9.3 | 6 | 50% | +1550% | +827% | 79% | -85% | -23% | +680% | +18% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 77; median capture 28%, median share of time held 36%, median round trips 5, median re-buy price vs the previous exit +35.1% (100% of re-entries above the exit price), median worst stock drawdown in the span -55% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 6920.T | 2012-02-06 → 2026-08-20 | 14.5 | 7 | 38% | +14479% | +1954% | 61% | -76% | -20% | +660% | +23% |
| CSU.TO | 2009-05-08 → 2025-07-23 | 16.2 | 8 | 57% | +14338% | +1786% | 59% | -30% | +1% | +429% | +20% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 53% | +9097% | +936% | 52% | -64% | -11% | +307% | +35% |
| TDG | 2008-01-03 → 2025-08-21 | 17.6 | 7 | 30% | +7782% | +132% | 19% | -63% | -13% | +127% | +43% |
| NFLX | 2010-02-03 → 2022-01-05 | 11.9 | 7 | 49% | +6313% | +385% | 38% | -82% | -28% | +173% | +37% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 3 | 31% | +6125% | +162% | 23% | -48% | -12% | +234% | +853% |
| NVDA | 2017-05-16 → 2026-11-05 | 9.5 | 6 | 51% | +5296% | +207% | 28% | -66% | -15% | +151% | +50% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 5 | 15% | +5064% | +100% | 18% | -38% | -11% | +41% | +189% |
| MELI | 2010-04-19 → 2025-08-14 | 15.3 | 16 | 40% | +4761% | +7% | 2% | -69% | -27% | +37% | +23% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 7 | 48% | +4069% | +393% | 43% | -52% | -27% | +191% | +37% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 10 | 50% | +4031% | +822% | 60% | -53% | -11% | +175% | +11% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 13 | 36% | +3999% | -21% | -6% | -59% | -27% | +45% | +16% |
| RHM.DE | 2010-12-23 → 2026-02-27 | 15.2 | 2 | 7% | +3345% | -19% | -6% | -65% | -12% | -8% | +4156% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 9 | 35% | +3268% | +116% | 22% | -64% | -17% | +139% | +28% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 22% | +3042% | +665% | 59% | -72% | +27% | +158% | +125% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 10 | 35% | +2740% | +32% | 8% | -54% | -18% | +109% | +14% |
| FIX | 2020-10-13 → 2026-08-31 | 5.9 | 3 | 55% | +2715% | +665% | 61% | -46% | -9% | +210% | +109% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 7 | 32% | +2436% | +379% | 48% | -66% | -22% | +349% | +16% |
| RMS.PA | 2009-09-14 → 2025-07-23 | 15.9 | 18 | 44% | +2134% | +52% | 13% | -46% | -13% | +43% | +15% |
| 6857.T | 2019-04-24 → 2026-11-20 | 7.6 | 4 | 36% | +2104% | +206% | 36% | -55% | -19% | +120% | +134% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| DPLM.L | 2010-11-18 → 2026-11-19 | 16.0 | 16 | 44% | +1904% | +18% | 5% | -48% | -19% | +25% | +16% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 48% | +1826% | +69% | 18% | -51% | -19% | +83% | +20% |
| META | 2013-08-15 → 2026-12-31 | 13.4 | 11 | 50% | +1819% | +84% | 21% | -77% | -15% | +71% | +23% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 29% | +1738% | +12% | 4% | -61% | -5% | +13% | +507% |
| SIKA.SW | 2009-07-31 → 2024-07-05 | 14.9 | 4 | 25% | +1734% | +204% | 38% | -52% | -7% | +95% | +16% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| HEI | 2011-11-03 → 2026-03-10 | 14.3 | 6 | 15% | +1617% | +0% | 0% | -58% | -13% | +23% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 57% | +1578% | +245% | 44% | -51% | -14% | +112% | +12% |
| XYZ | 2016-12-13 → 2021-10-05 | 4.8 | 4 | 55% | +1577% | +62% | 17% | -62% | -45% | +317% | +32% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 24, 2009: 35, 2010: 42, 2011: 46, 2012: 70, 2013: 52, 2014: 58, 2015: 72, 2016: 70, 2017: 74, 2018: 81, 2019: 77, 2020: 72, 2021: 90, 2022: 98, 2023: 57, 2024: 72, 2025: 83, 2026: 84. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AMZN | 2008-11-28 | 2021-06-30 | 117 | 2008, 2009, 2010, 2011, 2012, 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| TDG | 2008-12-31 | 2025-10-31 | 112 | 2008, 2009, 2010, 2012, 2013, 2014, 2015, 2016, 2017, 2019, 2020, 2024, 2025 |
| CSU.TO | 2010-05-31 | 2025-09-30 | 110 | 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2020, 2021, 2024, 2025 |
| BKNG | 2008-11-28 | 2025-12-31 | 99 | 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2015, 2024, 2025 |
| NFLX | 2010-01-29 | 2020-01-31 | 96 | 2010, 2011, 2012, 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| LOTB.BR | 2008-11-28 | 2025-04-30 | 93 | 2008, 2009, 2010, 2013, 2015, 2016, 2017, 2021, 2022, 2023, 2024, 2025 |
| MPWR | 2009-02-27 | 2025-01-31 | 92 | 2009, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| MELI | 2010-12-31 | 2025-10-31 | 91 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| AXON | 2013-07-31 | 2026-04-30 | 91 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| NVDA | 2017-04-28 | 2026-11-30 | 85 | 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026 |
| ANET | 2017-07-31 | 2026-12-31 | 81 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| URI | 2012-09-28 | 2026-01-30 | 79 | 2012, 2013, 2014, 2015, 2018, 2022, 2023, 2024, 2025, 2026 |
| SHOP.TO | 2017-12-29 | 2026-10-30 | 76 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| 2382.HK | 2014-04-30 | 2022-02-28 | 75 | 2014, 2015, 2016, 2017, 2018, 2019, 2021, 2022 |
| CPRT | 2008-11-28 | 2024-11-29 | 73 | 2008, 2009, 2017, 2018, 2019, 2020, 2021, 2023, 2024 |
| ISRG | 2008-11-28 | 2025-08-29 | 71 | 2008, 2009, 2011, 2012, 2013, 2017, 2018, 2019, 2020, 2024, 2025 |
| DXCM | 2014-02-28 | 2022-03-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| ADBE | 2016-05-31 | 2022-01-31 | 69 | 2016, 2017, 2018, 2019, 2020, 2021, 2022 |
| AVGO | 2014-11-28 | 2026-12-31 | 67 | 2014, 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| ULTA | 2010-08-31 | 2023-07-31 | 67 | 2010, 2011, 2012, 2013, 2016, 2017, 2022, 2023 |
| RMS.PA | 2008-11-28 | 2024-12-31 | 66 | 2008, 2009, 2010, 2012, 2013, 2021, 2022, 2023, 2024 |
| REA.AX | 2010-01-29 | 2025-07-31 | 66 | 2010, 2011, 2012, 2013, 2014, 2015, 2025 |
| MC.PA | 2011-05-31 | 2023-08-31 | 65 | 2011, 2012, 2018, 2019, 2020, 2021, 2022, 2023 |
| GMAB.CO | 2014-01-31 | 2022-03-31 | 65 | 2014, 2015, 2016, 2017, 2018, 2020, 2021, 2022 |
| REGN | 2011-10-31 | 2024-03-29 | 65 | 2011, 2012, 2013, 2014, 2015, 2016, 2023, 2024 |
| FTNT | 2012-06-29 | 2023-10-31 | 64 | 2012, 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2023 |
| PANW | 2015-06-30 | 2025-08-29 | 64 | 2015, 2016, 2019, 2020, 2022, 2023, 2024, 2025 |
| DOL.TO | 2012-12-31 | 2026-04-30 | 64 | 2012, 2013, 2014, 2016, 2017, 2018, 2023, 2024, 2025, 2026 |
| 6920.T | 2017-06-30 | 2023-02-28 | 64 | 2017, 2018, 2019, 2020, 2021, 2022, 2023 |
| 0700.HK | 2014-01-31 | 2019-03-29 | 63 | 2014, 2015, 2016, 2017, 2018, 2019 |
| AAPL | 2008-11-28 | 2016-05-31 | 62 | 2008, 2009, 2010, 2011, 2012, 2013, 2015, 2016 |
| NOW | 2015-04-30 | 2025-09-30 | 62 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| 0027.HK | 2011-02-28 | 2019-01-31 | 60 | 2011, 2012, 2013, 2014, 2015, 2018, 2019 |
| EVO.ST | 2017-10-31 | 2022-08-31 | 59 | 2017, 2018, 2019, 2020, 2021, 2022 |
| HEI | 2011-10-31 | 2026-02-27 | 59 | 2011, 2012, 2017, 2018, 2019, 2020, 2023, 2025, 2026 |
| VEEV | 2017-05-31 | 2022-03-31 | 59 | 2017, 2018, 2019, 2020, 2021, 2022 |
| ERF.PA | 2012-05-31 | 2022-05-31 | 59 | 2012, 2013, 2014, 2017, 2018, 2021, 2022 |
| KLAC | 2012-07-31 | 2026-05-29 | 58 | 2012, 2017, 2018, 2020, 2021, 2022, 2023, 2026 |
| NEM.DE | 2015-08-31 | 2021-02-26 | 58 | 2015, 2016, 2017, 2018, 2019, 2020, 2021 |
| NVMI.TA | 2017-12-29 | 2026-12-31 | 58 | 2017, 2018, 2019, 2021, 2022, 2023, 2025, 2026 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 16, 2009: 23, 2010: 27, 2011: 29, 2012: 35, 2013: 33, 2014: 44, 2015: 59, 2016: 57, 2017: 50, 2018: 53, 2019: 55, 2020: 51, 2021: 64, 2022: 64, 2023: 27, 2024: 38, 2025: 53, 2026: 57. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AMZN | 2008-11-28 | 2021-06-30 | 117 | 2008, 2009, 2010, 2011, 2012, 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| CSU.TO | 2010-05-31 | 2025-09-30 | 110 | 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2020, 2021, 2024, 2025 |
| NFLX | 2010-01-29 | 2020-01-31 | 96 | 2010, 2011, 2012, 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| MELI | 2010-12-31 | 2025-10-31 | 91 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| BKNG | 2008-11-28 | 2024-12-31 | 85 | 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2015, 2024 |
| AXON | 2014-11-28 | 2026-04-30 | 75 | 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| 2382.HK | 2014-04-30 | 2022-02-28 | 75 | 2014, 2015, 2016, 2017, 2018, 2019, 2021, 2022 |
| TDG | 2012-01-31 | 2025-10-31 | 74 | 2012, 2013, 2014, 2015, 2016, 2017, 2020, 2025 |
| DXCM | 2014-02-28 | 2022-03-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| LOTB.BR | 2015-12-31 | 2025-04-30 | 68 | 2015, 2016, 2017, 2021, 2022, 2023, 2024, 2025 |
| NVDA | 2017-07-31 | 2026-11-30 | 67 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| SHOP.TO | 2018-10-31 | 2026-10-30 | 66 | 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| REA.AX | 2010-01-29 | 2025-07-31 | 66 | 2010, 2011, 2012, 2013, 2014, 2015, 2025 |
| ANET | 2017-07-31 | 2026-12-31 | 64 | 2017, 2018, 2019, 2024, 2025, 2026 |
| AAPL | 2008-11-28 | 2016-05-31 | 62 | 2008, 2009, 2010, 2011, 2012, 2013, 2015, 2016 |
| MPWR | 2015-06-30 | 2022-11-30 | 59 | 2015, 2016, 2017, 2018, 2021, 2022 |
| ERF.PA | 2012-05-31 | 2022-05-31 | 59 | 2012, 2013, 2014, 2017, 2018, 2021, 2022 |
| VEEV | 2017-05-31 | 2022-03-31 | 59 | 2017, 2018, 2019, 2020, 2021, 2022 |
| NOW | 2015-07-31 | 2025-09-30 | 59 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| ULTA | 2010-08-31 | 2017-09-29 | 58 | 2010, 2011, 2012, 2013, 2016, 2017 |
| AVGO | 2015-04-30 | 2026-12-31 | 56 | 2015, 2016, 2017, 2018, 2025, 2026 |
| DPLM.L | 2011-03-31 | 2026-12-31 | 54 | 2011, 2012, 2013, 2014, 2021, 2022, 2026 |
| TSLA | 2013-11-29 | 2023-01-31 | 53 | 2013, 2014, 2015, 2016, 2020, 2021, 2022, 2023 |
| PME.AX | 2021-04-30 | 2026-04-30 | 52 | 2021, 2022, 2023, 2024, 2025, 2026 |
| DOL.TO | 2013-05-31 | 2024-06-28 | 50 | 2013, 2014, 2016, 2017, 2018, 2023, 2024 |
| FTNT | 2015-11-30 | 2023-10-31 | 50 | 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| EVO.ST | 2018-07-31 | 2022-08-31 | 50 | 2018, 2019, 2020, 2021, 2022 |
| 0700.HK | 2015-04-30 | 2019-03-29 | 48 | 2015, 2016, 2017, 2018, 2019 |
| ADBE | 2017-11-30 | 2021-10-29 | 48 | 2017, 2018, 2019, 2020, 2021 |
| FIX | 2023-02-28 | 2026-12-31 | 47 | 2023, 2024, 2025, 2026 |
| ISRG | 2008-11-28 | 2020-01-31 | 46 | 2008, 2009, 2011, 2012, 2013, 2018, 2019, 2020 |
| CMG | 2010-11-30 | 2022-05-31 | 46 | 2010, 2011, 2012, 2015, 2020, 2021, 2022 |
| CRM | 2008-11-28 | 2020-11-30 | 46 | 2008, 2009, 2010, 2011, 2012, 2019, 2020 |
| INCY | 2011-10-31 | 2026-12-31 | 45 | 2011, 2012, 2014, 2015, 2016, 2017, 2026 |
| NTRA | 2021-01-29 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| UTHR | 2008-11-28 | 2016-02-29 | 44 | 2008, 2009, 2010, 2014, 2015, 2016 |
| PANW | 2015-11-30 | 2025-06-30 | 44 | 2015, 2016, 2019, 2020, 2022, 2023, 2024, 2025 |
| ILMN | 2008-11-28 | 2019-09-30 | 43 | 2008, 2009, 2010, 2014, 2015, 2016, 2019 |
| TEAM | 2018-12-31 | 2022-06-30 | 43 | 2018, 2019, 2020, 2021, 2022 |
| SMCI | 2011-08-31 | 2025-08-29 | 42 | 2011, 2012, 2015, 2016, 2024, 2025 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 9, 2009: 18, 2010: 17, 2011: 16, 2012: 18, 2013: 20, 2014: 23, 2015: 21, 2016: 22, 2017: 22, 2018: 24, 2019: 17, 2020: 16, 2021: 14, 2022: 24, 2023: 22, 2024: 20, 2025: 21, 2026: 20. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NFLX | 2010-01-29 | 2019-03-29 | 52 | 2010, 2011, 2014, 2015, 2016, 2017, 2018, 2019 |
| BKNG | 2008-11-28 | 2013-11-29 | 46 | 2008, 2009, 2010, 2011, 2012, 2013 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 42 | 2014, 2015, 2016, 2017, 2018 |
| CSU.TO | 2010-06-30 | 2016-05-31 | 41 | 2010, 2011, 2012, 2013, 2014, 2015, 2016 |
| DXCM | 2014-02-28 | 2020-07-31 | 39 | 2014, 2015, 2016, 2019, 2020 |
| TSLA | 2013-11-29 | 2022-09-30 | 39 | 2013, 2014, 2015, 2020, 2021, 2022 |
| SHOP.TO | 2018-10-31 | 2021-11-30 | 38 | 2018, 2019, 2020, 2021 |
| NVDA | 2017-07-31 | 2025-09-30 | 38 | 2017, 2018, 2021, 2022, 2024, 2025 |
| ULTA | 2010-09-30 | 2017-01-31 | 38 | 2010, 2011, 2012, 2013, 2016, 2017 |
| REA.AX | 2010-01-29 | 2014-08-29 | 37 | 2010, 2011, 2013, 2014 |
| AMZN | 2008-12-31 | 2018-08-31 | 34 | 2008, 2009, 2010, 2011, 2016, 2017, 2018 |
| FIX | 2023-02-28 | 2026-07-31 | 32 | 2023, 2024, 2025, 2026 |
| 6920.T | 2019-10-31 | 2022-02-28 | 29 | 2019, 2020, 2021, 2022 |
| AXON | 2014-12-31 | 2025-06-30 | 29 | 2014, 2015, 2019, 2020, 2024, 2025 |
| HTHT | 2016-11-30 | 2019-03-29 | 28 | 2016, 2017, 2018, 2019 |
| ANET | 2017-08-31 | 2024-12-31 | 26 | 2017, 2018, 2024 |
| AAPL | 2008-11-28 | 2012-11-30 | 26 | 2008, 2009, 2010, 2011, 2012 |
| EVO.ST | 2018-07-31 | 2022-01-31 | 25 | 2018, 2020, 2021, 2022 |
| MELI | 2010-12-31 | 2020-12-31 | 25 | 2010, 2011, 2017, 2018, 2019, 2020 |
| ILMN | 2008-11-28 | 2015-08-31 | 25 | 2008, 2009, 2014, 2015 |
| PLTR | 2024-09-30 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| ERF.PA | 2012-05-31 | 2014-03-31 | 23 | 2012, 2013, 2014 |
| FTAI | 2024-01-31 | 2026-02-27 | 23 | 2024, 2025, 2026 |
| VEEV | 2017-05-31 | 2020-06-30 | 22 | 2017, 2018, 2019, 2020 |
| 0027.HK | 2012-10-31 | 2014-07-31 | 22 | 2012, 2013, 2014 |
| FTNT | 2019-11-29 | 2023-05-31 | 20 | 2019, 2021, 2022, 2023 |
| TWLO | 2019-04-30 | 2020-10-30 | 19 | 2019, 2020 |
| CMG | 2010-11-30 | 2012-06-29 | 19 | 2010, 2011, 2012 |
| AVGO | 2015-04-30 | 2016-09-30 | 18 | 2015, 2016 |
| CRDO | 2025-05-30 | 2026-10-30 | 18 | 2025, 2026 |
| PME.AX | 2022-06-30 | 2025-08-29 | 17 | 2022, 2023, 2024, 2025 |
| PANW | 2015-11-30 | 2023-04-28 | 17 | 2015, 2016, 2022, 2023 |
| REGN | 2012-12-31 | 2015-01-30 | 17 | 2012, 2013, 2014, 2015 |
| TEAM | 2018-12-31 | 2020-05-29 | 17 | 2018, 2019, 2020 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| SMCI | 2015-02-27 | 2025-03-31 | 16 | 2015, 2016, 2024, 2025 |
| INCY | 2014-08-29 | 2015-11-30 | 16 | 2014, 2015 |
| INSM | 2025-01-31 | 2026-04-30 | 15 | 2025, 2026 |
| ESLT.TA | 2008-11-28 | 2026-12-31 | 15 | 2008, 2009, 2010, 2026 |
| LOTB.BR | 2016-01-29 | 2024-02-29 | 14 | 2016, 2017, 2022, 2023, 2024 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 9, 2009: 18, 2010: 17, 2011: 16, 2012: 18, 2013: 20, 2014: 23, 2015: 21, 2016: 22, 2017: 22, 2018: 24, 2019: 17, 2020: 16, 2021: 14, 2022: 24, 2023: 22, 2024: 20, 2025: 21, 2026: 20. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NFLX | 2010-01-29 | 2019-03-29 | 52 | 2010, 2011, 2014, 2015, 2016, 2017, 2018, 2019 |
| BKNG | 2008-11-28 | 2013-11-29 | 46 | 2008, 2009, 2010, 2011, 2012, 2013 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 42 | 2014, 2015, 2016, 2017, 2018 |
| CSU.TO | 2010-06-30 | 2016-05-31 | 41 | 2010, 2011, 2012, 2013, 2014, 2015, 2016 |
| DXCM | 2014-02-28 | 2020-07-31 | 39 | 2014, 2015, 2016, 2019, 2020 |
| TSLA | 2013-11-29 | 2022-09-30 | 39 | 2013, 2014, 2015, 2020, 2021, 2022 |
| SHOP.TO | 2018-10-31 | 2021-11-30 | 38 | 2018, 2019, 2020, 2021 |
| NVDA | 2017-07-31 | 2025-09-30 | 38 | 2017, 2018, 2021, 2022, 2024, 2025 |
| ULTA | 2010-09-30 | 2017-01-31 | 38 | 2010, 2011, 2012, 2013, 2016, 2017 |
| REA.AX | 2010-01-29 | 2014-08-29 | 37 | 2010, 2011, 2013, 2014 |
| AMZN | 2008-12-31 | 2018-08-31 | 34 | 2008, 2009, 2010, 2011, 2016, 2017, 2018 |
| FIX | 2023-02-28 | 2026-07-31 | 32 | 2023, 2024, 2025, 2026 |
| 6920.T | 2019-10-31 | 2022-02-28 | 29 | 2019, 2020, 2021, 2022 |
| AXON | 2014-12-31 | 2025-06-30 | 29 | 2014, 2015, 2019, 2020, 2024, 2025 |
| HTHT | 2016-11-30 | 2019-03-29 | 28 | 2016, 2017, 2018, 2019 |
| ANET | 2017-08-31 | 2024-12-31 | 26 | 2017, 2018, 2024 |
| AAPL | 2008-11-28 | 2012-11-30 | 26 | 2008, 2009, 2010, 2011, 2012 |
| EVO.ST | 2018-07-31 | 2022-01-31 | 25 | 2018, 2020, 2021, 2022 |
| MELI | 2010-12-31 | 2020-12-31 | 25 | 2010, 2011, 2017, 2018, 2019, 2020 |
| ILMN | 2008-11-28 | 2015-08-31 | 25 | 2008, 2009, 2014, 2015 |
| PLTR | 2024-09-30 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| ERF.PA | 2012-05-31 | 2014-03-31 | 23 | 2012, 2013, 2014 |
| FTAI | 2024-01-31 | 2026-02-27 | 23 | 2024, 2025, 2026 |
| VEEV | 2017-05-31 | 2020-06-30 | 22 | 2017, 2018, 2019, 2020 |
| 0027.HK | 2012-10-31 | 2014-07-31 | 22 | 2012, 2013, 2014 |
| FTNT | 2019-11-29 | 2023-05-31 | 20 | 2019, 2021, 2022, 2023 |
| TWLO | 2019-04-30 | 2020-10-30 | 19 | 2019, 2020 |
| CMG | 2010-11-30 | 2012-06-29 | 19 | 2010, 2011, 2012 |
| AVGO | 2015-04-30 | 2016-09-30 | 18 | 2015, 2016 |
| CRDO | 2025-05-30 | 2026-10-30 | 18 | 2025, 2026 |
| PME.AX | 2022-06-30 | 2025-08-29 | 17 | 2022, 2023, 2024, 2025 |
| PANW | 2015-11-30 | 2023-04-28 | 17 | 2015, 2016, 2022, 2023 |
| REGN | 2012-12-31 | 2015-01-30 | 17 | 2012, 2013, 2014, 2015 |
| TEAM | 2018-12-31 | 2020-05-29 | 17 | 2018, 2019, 2020 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| SMCI | 2015-02-27 | 2025-03-31 | 16 | 2015, 2016, 2024, 2025 |
| INCY | 2014-08-29 | 2015-11-30 | 16 | 2014, 2015 |
| INSM | 2025-01-31 | 2026-04-30 | 15 | 2025, 2026 |
| ESLT.TA | 2008-11-28 | 2026-12-31 | 15 | 2008, 2009, 2010, 2026 |
| LOTB.BR | 2016-01-29 | 2024-02-29 | 14 | 2016, 2017, 2022, 2023, 2024 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 10, 2009: 22, 2010: 19, 2011: 19, 2012: 20, 2013: 17, 2014: 20, 2015: 23, 2016: 19, 2017: 21, 2018: 21, 2019: 19, 2020: 18, 2021: 17, 2022: 29, 2023: 25, 2024: 20, 2025: 17, 2026: 19. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| 6920.T | 2017-06-30 | 2023-01-31 | 53 | 2017, 2018, 2019, 2020, 2021, 2022, 2023 |
| NVDA | 2017-04-28 | 2025-03-31 | 48 | 2017, 2018, 2021, 2022, 2023, 2024, 2025 |
| SHOP.TO | 2017-12-29 | 2021-11-30 | 45 | 2017, 2018, 2019, 2020, 2021 |
| NFLX | 2010-01-29 | 2019-02-28 | 44 | 2010, 2011, 2014, 2015, 2016, 2017, 2018, 2019 |
| BKNG | 2008-11-28 | 2012-06-29 | 41 | 2008, 2009, 2010, 2011, 2012 |
| 0027.HK | 2011-02-28 | 2014-05-30 | 40 | 2011, 2012, 2013, 2014 |
| TSLA | 2013-11-29 | 2022-09-30 | 39 | 2013, 2014, 2015, 2020, 2021, 2022 |
| ULTA | 2010-11-30 | 2023-04-28 | 37 | 2010, 2011, 2012, 2013, 2016, 2017, 2022, 2023 |
| 2382.HK | 2014-04-30 | 2018-07-31 | 36 | 2014, 2015, 2016, 2017, 2018 |
| ANET | 2017-08-31 | 2024-06-28 | 35 | 2017, 2018, 2022, 2023, 2024 |
| GMAB.CO | 2014-01-31 | 2017-05-31 | 33 | 2014, 2015, 2016, 2017 |
| DXCM | 2014-02-28 | 2020-07-31 | 32 | 2014, 2015, 2016, 2019, 2020 |
| REA.AX | 2010-01-29 | 2014-05-30 | 31 | 2010, 2011, 2013, 2014 |
| AMZN | 2008-12-31 | 2017-04-28 | 27 | 2008, 2009, 2010, 2016, 2017 |
| REGN | 2011-10-31 | 2013-12-31 | 26 | 2011, 2012, 2013 |
| FIX | 2023-02-28 | 2026-07-31 | 25 | 2023, 2024, 2025, 2026 |
| EVO.ST | 2018-07-31 | 2022-01-31 | 25 | 2018, 2020, 2021, 2022 |
| HTHT | 2016-11-30 | 2019-03-29 | 25 | 2016, 2017, 2018, 2019 |
| PLTR | 2024-09-30 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| PANW | 2015-06-30 | 2023-11-30 | 24 | 2015, 2016, 2022, 2023 |
| GILD | 2008-11-28 | 2014-09-30 | 24 | 2008, 2009, 2013, 2014 |
| AXON | 2013-08-30 | 2024-04-30 | 23 | 2013, 2014, 2015, 2019, 2020, 2024 |
| ILMN | 2008-11-28 | 2015-02-27 | 23 | 2008, 2009, 2014, 2015 |
| FTAI | 2023-12-29 | 2026-02-27 | 22 | 2023, 2024, 2025, 2026 |
| ERF.PA | 2012-05-31 | 2014-02-28 | 22 | 2012, 2013, 2014 |
| AVGO | 2014-11-28 | 2016-09-30 | 21 | 2014, 2015, 2016 |
| TEAM | 2018-08-31 | 2020-05-29 | 21 | 2018, 2019, 2020 |
| NEM.DE | 2015-09-30 | 2019-01-31 | 20 | 2015, 2016, 2017, 2019 |
| PNDORA.CO | 2014-03-31 | 2016-05-31 | 20 | 2014, 2015, 2016 |
| CRDO | 2025-02-28 | 2026-10-30 | 19 | 2025, 2026 |
| WTC.AX | 2018-11-30 | 2023-07-31 | 19 | 2018, 2019, 2022, 2023 |
| APP | 2024-11-29 | 2026-06-30 | 19 | 2024, 2025, 2026 |
| TWLO | 2019-04-30 | 2020-09-30 | 17 | 2019, 2020 |
| MELI | 2010-12-31 | 2020-12-31 | 17 | 2010, 2011, 2017, 2018, 2020 |
| LOTB.BR | 2009-01-30 | 2016-12-30 | 17 | 2009, 2010, 2016 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| ALL.AX | 2016-07-29 | 2017-10-31 | 16 | 2016, 2017 |
| CSU.TO | 2011-09-30 | 2015-10-30 | 16 | 2011, 2012, 2013, 2015 |
| FTNT | 2012-06-29 | 2023-03-31 | 16 | 2012, 2018, 2019, 2022, 2023 |
| CMG | 2010-11-30 | 2012-06-29 | 15 | 2010, 2011, 2012 |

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
| RHM.DE | 2023 | 2010-05-31 | 2010-12-31 | +3933% |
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

- FMP symbols requested: 1230; with income statements: 1229; with ≥ 40 quarters (10y): 1103; median first quarter: 2001-12-31; median earnings rows: 72
- Tickers with usable quarters: 1229; median quarters per ticker: 74; earliest usable quarter overall: 1985-01-31

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
