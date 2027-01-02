# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-02 04:28 UTC · 229 month-ends 2007-12-31 → 2026-12-31 · 1044 tickers with prices · 1069 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 13367 | +0.5% | +1.7% | +3.5% | +7.2% | 50% | +19.2% | +1.3% |
| 2 | 13610 | +0.3% | +0.8% | +1.7% | +3.8% | 51% | +15.7% | -2.2% |
| 3 | 13667 | +0.3% | +0.8% | +1.4% | +2.6% | 50% | +14.6% | -3.3% |
| 4 | 13775 | +0.3% | +1.1% | +2.1% | +4.4% | 52% | +16.3% | -1.6% |
| 5 | 13755 | +0.4% | +1.0% | +1.7% | +4.1% | 53% | +16.0% | -1.8% |
| 6 | 13675 | +0.5% | +1.4% | +2.9% | +5.9% | 54% | +17.8% | -0.1% |
| 7 | 13693 | +0.4% | +1.3% | +2.9% | +6.7% | 55% | +18.6% | +0.7% |
| 8 | 13593 | +0.6% | +1.9% | +3.6% | +6.7% | 54% | +18.7% | +0.8% |
| 9 | 13532 | +0.6% | +1.8% | +4.1% | +8.3% | 57% | +20.2% | +2.3% |
| 10 | 13332 | +0.8% | +2.4% | +5.0% | +10.2% | 56% | +22.1% | +4.2% |

Top decile minus bottom decile, 12M excess return: **+3.0 pp**; rank correlation of decile vs 12M excess: **0.64**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 127660 | 13.1% | 2.9% | 5.6% |
| Score decile 10 | 12505 | 19.1% | 4.8% | 8.0% |
| Score decile 1 | 12547 | 15.5% | 4.4% | 6.4% |
| Score top quintile ∩ buy state | 8936 | 18.1% | 4.6% | 6.8% |
| Score top decile ∩ buy state | 4711 | 19.4% | 5.8% | 7.9% |
| Financials lane top decile ∩ buy state | 787 | 14.6% | 1.4% | 4.2% |
| Current gates proxy | 12357 | 16.8% | 4.9% | 8.7% |
| Inflection (buy state + accelerating growth) | 15842 | 15.9% | 4.0% | 5.8% |
| Score top quintile ∩ buy state OR Inflection | 20197 | 15.7% | 3.6% | 5.6% |
| Buy state, any score (all tickers) | 52135 | 12.9% | 2.8% | 5.4% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +12.5% / 60% (n=7743)
- 2020–22: +3.1% / 49% (n=2279)
- 2023–26: +9.4% / 51% (n=2483)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 71340 | +0.7% / +0.3% | 52% | +2.2% / +1.0% | 53% | +7.7% / +2.3% | 53% | +0.1% | +0.4% |
| Caution | 34623 | +0.3% / +0.1% | 51% | +0.8% / +0.1% | 51% | +3.4% / +0.0% | 50% | -0.0% | -1.2% |
| Ignition | 15 | +3.7% / +2.4% | 67% | +9.1% / +3.6% | 53% | +22.5% / +0.8% | 50% | +3.7% | +19.4% |
| Pullback-buy | 305 | +0.3% / -0.5% | 47% | +1.0% / -0.5% | 49% | +5.0% / +1.6% | 53% | +0.2% | +0.7% |
| Breakout | 6733 | +0.2% / -0.0% | 50% | +0.7% / -0.4% | 49% | +5.8% / +1.0% | 52% | -0.1% | +1.9% |
| Confirmed trend | 48540 | +0.4% / +0.1% | 51% | +1.0% / +0.1% | 50% | +5.7% / +1.2% | 52% | +0.1% | +1.9% |
| Base | 52728 | +0.1% / +0.0% | 50% | +0.5% / -0.0% | 50% | +2.3% / -0.1% | 50% | -0.2% | -1.7% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 7602 | +1.0% | +3.1% | +11.8% | 60% |
| Caution | 4195 | +0.4% | +1.7% | +7.2% | 54% |
| Pullback-buy | 72 | +3.0% | +3.7% | +6.0% | 58% |
| Breakout | 1171 | +0.4% | +1.2% | +9.9% | 55% |
| Confirmed trend | 8155 | +0.7% | +2.2% | +10.1% | 56% |
| Base | 5701 | +0.6% | +1.4% | +6.3% | 56% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2007-12-31 → 2026-11-30 (228 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +10.2% | +19.3% | 0.60 | -29.9% | 49% | 4 |
| Financials lane: top quintile ∩ Buy state | +9.8% | +17.3% | 0.63 | -37.3% | 55% | 8 |
| Score top decile | +18.5% | +20.4% | 0.94 | -50.5% | 68% | 58 |
| Score top quintile ∩ Buy state | +17.0% | +19.3% | 0.92 | -48.1% | 63% | 42 |
| Score top decile ∩ Buy state | +19.8% | +20.5% | 0.99 | -47.6% | 63% | 22 |
| Score top decile ∩ Confirmed trend | +21.1% | +20.7% | 1.04 | -44.1% | 64% | 19 |
| Buy state only (all tickers) | +13.5% | +15.8% | 0.89 | -45.3% | 67% | 243 |
| Inflection (buy state + accelerating growth) | +14.5% | +17.8% | 0.86 | -49.5% | 62% | 74 |
| Score top quintile ∩ Buy state OR Inflection | +14.5% | +17.3% | 0.87 | -49.8% | 63% | 93 |
| Current gates proxy (beat≥2Q, rev≥20%) | +20.6% | +21.3% | 0.99 | -55.6% | 65% | 60 |
| 12-1 momentum top decile (all) | +19.7% | +20.5% | 0.99 | -53.5% | 69% | 94 |
| Scored universe (equal weight) | +15.0% | +17.5% | 0.89 | -45.6% | 65% | 593 |
| All tickers (equal weight) | +13.7% | +17.9% | 0.81 | -50.0% | 65% | 935 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +22.8% | +17.8% | 1.25 | -25.5% | 59% | 22 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +23.6% | +18.0% | 1.27 | -27.6% | 60% | 19 |
| Score top decile + NDX storm-warning regime | +20.6% | +16.5% | 1.22 | -22.6% | 62% | 58 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +18.0% | +15.4% | 1.16 | -21.1% | 57% | 74 |
| Scored universe (equal weight) + NDX storm-warning regime | +16.1% | +14.0% | 1.14 | -20.7% | 58% | 593 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +23.0% | +17.9% | 1.25 | -23.5% | 59% | 22 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +23.8% | +18.2% | 1.27 | -25.9% | 60% | 19 |
| Score top decile + NDX storm-warning, all-or-nothing | +20.9% | +16.7% | 1.23 | -22.6% | 62% | 58 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +18.1% | +15.6% | 1.15 | -21.1% | 57% | 74 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +16.1% | +14.3% | 1.12 | -23.8% | 59% | 593 |
| S&P 500 | +8.7% | +15.6% | 0.62 | -47.5% | 63% |  |
| S&P 500 + NDX storm-warning regime | +11.0% | +12.7% | 0.89 | -19.1% | 57% |  |
| MSCI ACWI (ETF) | +8.1% | +16.5% | 0.55 | -51.7% | 62% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **1986** across 832 tickers (1488 episodes in names with fundamentals). Median gain 180%, median length 634 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 1986 | 92% | **73%** | 39% | 43% |
| Technical buy state (any) | with fundamentals | 1488 | 93% | **75%** | 40% | 43% |
| Score top quintile | with fundamentals | 1488 | 50% | **40%** | 32% |  |
| Score top quintile ∩ buy state | with fundamentals | 1488 | 43% | **29%** | 16% | 31% |
| Current gates proxy | with fundamentals | 1488 | 34% | **22%** | 15% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 1488 | 75% | **51%** | 26% | 35% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 1488 | 80% | **56%** | 29% | 37% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=1944): median drawdown from peak when the state first turned Caution/Exit **-17%**; median worst drawdown in the 12 months after the peak -38%; episodes with no Caution/Exit within the sample: 2%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2008 | 271 | 24% | 33% | 41% | 66% |
| 2009 | 114 | 20% | 37% | 46% | 60% |
| 2010 | 23 | 35% | 48% | 48% | 61% |
| 2011 | 34 | 21% | 56% | 56% | 74% |
| 2012 | 84 | 30% | 57% | 61% | 88% |
| 2013 | 28 | 46% | 54% | 57% | 89% |
| 2014 | 12 | 42% | 58% | 67% | 92% |
| 2015 | 18 | 56% | 83% | 89% | 100% |
| 2016 | 76 | 34% | 68% | 72% | 87% |
| 2017 | 25 | 52% | 76% | 80% | 92% |
| 2018 | 27 | 70% | 93% | 96% | 100% |
| 2019 | 46 | 63% | 72% | 83% | 87% |
| 2020 | 367 | 17% | 46% | 49% | 71% |
| 2021 | 9 | 11% | 33% | 33% | 44% |
| 2022 | 112 | 49% | 64% | 70% | 79% |
| 2023 | 70 | 37% | 71% | 74% | 87% |
| 2024 | 68 | 47% | 71% | 79% | 88% |
| 2025 | 87 | 20% | 52% | 55% | 82% |
| 2026 | 17 | 0% | 0% | 0% | 6% |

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
| ARGX.BR | 2016-12-22 | 2021-02-11 | +2362% | – |  | 2020-07-31 | 3% | no | -27% |
| URI | 2008-11-19 | 2014-11-25 | +2309% | 2012-12-31 | 7% | 2011-11-30 | 14% | yes | -14% |

## 7. Daily cadence — buy the day the confirmation prints (vs acting at month-ends)

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.


**Universe: core list + fintech add-on** (financials-lane names in the pooled growth top 5% with quality above the bottom quarter join the list; exclusions kept).

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +20.5% | -37.5% | 2026-11-20 | 1.10 | 1957 | 37% | +6.5% | -2.3% | 6% | 0% | 57 / 96 | 27.6 | 48 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +20.2% | -34.6% | 2026-11-20 | 1.12 | 1957 | 37% | +6.5% | -2.3% | 6% | 0% | 57 / 96 | 27.6 | 48 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +20.6% | -29.8% | 2011-10-04 | 1.13 | 1730 | 39% | +7.0% | -2.1% | 6% | 0% | 74 / 104 | 26.4 | 48 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +21.9% | -29.8% | 2026-11-20 | 1.17 | 1172 | 44% | +10.7% | -2.2% | 9% | 1% | 106 / 145 | 25.1 | 48 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +21.5% | -28.3% | 2023-03-13 | 1.19 | 1172 | 44% | +10.7% | -2.2% | 9% | 1% | 106 / 145 | 25.1 | 48 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +20.2% | -29.1% | 2011-10-07 | 1.15 | 1058 | 44% | +9.2% | -2.3% | 9% | 0% | 107 / 146 | 22.8 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +22.3% | -27.7% | 2018-12-24 | 1.18 | 978 | 48% | +13.0% | -0.7% | 11% | 1% | 132 / 175 | 25.2 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +22.1% | -26.9% | 2023-02-24 | 1.21 | 978 | 48% | +13.0% | -0.7% | 11% | 1% | 132 / 175 | 25.2 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +21.5% | -27.4% | 2023-03-13 | 1.18 | 978 | 49% | +13.0% | -0.7% | 11% | 1% | 132 / 175 | 25.2 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +20.7% | -28.2% | 2011-10-07 | 1.16 | 922 | 47% | +11.0% | -1.3% | 10% | 0% | 126 / 168 | 22.8 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +22.0% | -27.7% | 2018-12-24 | 1.25 | 1183 | 48% | +12.7% | -0.9% | 11% | 1% | 132 / 178 | 31.0 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +21.9% | -28.0% | 2018-12-24 | 1.26 | 1220 | 48% | +12.9% | -0.8% | 11% | 1% | 134 / 180 | 32.4 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +21.9% | -25.4% | 2011-10-03 | 1.25 | 943 | 51% | +28.4% | +0.4% | 15% | 3% | 190 / 320 | 44.5 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +22.8% | -26.7% | 2023-03-13 | 1.27 | 899 | 50% | +24.4% | -0.1% | 14% | 3% | 164 / 277 | 36.8 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +23.0% | -28.9% | 2011-11-25 | 1.22 | 969 | 48% | +15.6% | -0.6% | 12% | 2% | 140 / 196 | 28.0 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +22.8% | -29.2% | 2018-12-24 | 1.24 | 974 | 48% | +15.7% | -0.7% | 12% | 2% | 136 / 193 | 27.7 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +23.1% | -28.1% | 2023-03-13 | 1.24 | 982 | 48% | +16.0% | -0.6% | 12% | 2% | 140 / 192 | 27.9 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +19.8% | -27.3% | 2018-12-24 | 1.22 | 978 | 48% | +13.0% | -0.7% | 11% | 1% | 132 / 175 | 25.2 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +17.2% | -30.5% | 2019-03-04 | 1.13 | 978 | 48% | +13.0% | -0.7% | 11% | 1% | 132 / 175 | 25.2 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +19.1% | -31.5% | 2022-06-13 | 1.12 | 978 | 48% | +13.0% | -0.7% | 11% | 1% | 132 / 175 | 25.2 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +20.2% | -49.1% | 2009-03-20 | 0.98 | 978 | 48% | +13.0% | -0.7% | 11% | 1% | 132 / 175 | 25.2 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +19.2% | -26.9% | 2018-12-24 | 1.15 | 1009 | 49% | +9.2% | -0.2% | 9% | 1% | 108 / 152 | 22.6 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +21.1% | -26.7% | 2018-12-24 | 1.20 | 990 | 48% | +11.8% | -0.7% | 11% | 1% | 125 / 169 | 24.7 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +22.0% | -29.2% | 2023-02-24 | 1.21 | 820 | 45% | +12.2% | -2.1% | 10% | 1% | 119 / 165 | 20.0 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +21.4% | -26.9% | 2023-02-24 | 1.21 | 954 | 48% | +12.7% | -0.6% | 10% | 1% | 132 / 175 | 24.7 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +21.8% | -28.5% | 2023-02-24 | 1.22 | 883 | 48% | +12.9% | -0.8% | 10% | 1% | 131 / 175 | 22.8 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +21.4% | -30.1% | 2023-02-24 | 1.20 | 804 | 47% | +12.7% | -1.0% | 11% | 1% | 129 / 174 | 20.6 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +19.6% | -30.3% | 2023-10-27 | 1.12 | 709 | 47% | +11.8% | -0.9% | 9% | 1% | 129 / 171 | 17.9 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +24.8% | -26.9% | 2018-12-24 | 1.33 | 1262 | 48% | +14.1% | -0.8% | 11% | 1% | 119 / 162 | 30.1 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +24.2% | -27.0% | 2018-12-24 | 1.29 | 1262 | 48% | +13.8% | -0.8% | 11% | 1% | 119 / 162 | 30.1 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +16.8% | -27.7% | 2011-11-25 | 1.07 | 978 | 48% | +13.0% | -0.7% | 11% | 1% | 132 / 175 | 25.2 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +18.6% | -29.7% | 2011-11-25 | 1.14 | 978 | 48% | +13.0% | -0.7% | 11% | 1% | 132 / 175 | 25.2 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +16.8% | -29.1% | 2022-08-26 | 1.05 | 978 | 48% | +13.0% | -0.7% | 11% | 1% | 132 / 175 | 25.2 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +18.9% | -25.0% | 2011-12-28 | 1.15 | 978 | 48% | +13.0% | -0.7% | 11% | 1% | 132 / 175 | 25.2 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +28.4% | -29.8% | 2023-02-24 | 1.30 | 978 | 48% | +13.0% | -0.7% | 11% | 1% | 132 / 175 | 25.2 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +24.2% | -29.1% | 2023-02-24 | 1.23 | 978 | 48% | +13.0% | -0.7% | 11% | 1% | 132 / 175 | 25.2 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +23.5% | -28.4% | 2023-02-24 | 1.23 | 978 | 48% | +13.0% | -0.7% | 11% | 1% | 132 / 175 | 25.2 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +21.8% | -26.7% | 2018-12-24 | 1.21 | 1092 | 47% | +13.1% | -1.0% | 11% | 1% | 123 / 166 | 26.3 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +22.8% | -27.4% | 2020-04-03 | 1.24 | 1092 | 47% | +13.1% | -1.0% | 11% | 1% | 123 / 166 | 26.3 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +25.3% | -30.2% | 2020-04-03 | 1.30 | 1092 | 47% | +13.1% | -1.0% | 11% | 1% | 123 / 166 | 26.3 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +23.6% | -28.6% | 2020-04-03 | 1.26 | 1092 | 47% | +13.1% | -1.0% | 11% | 1% | 123 / 166 | 26.3 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +26.2% | -31.5% | 2020-04-03 | 1.31 | 1092 | 47% | +13.1% | -1.0% | 11% | 1% | 123 / 166 | 26.3 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +26.2% | -31.7% | 2020-04-03 | 1.32 | 1092 | 47% | +13.1% | -1.0% | 11% | 1% | 123 / 166 | 26.3 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +22.9% | -27.6% | 2020-04-03 | 1.24 | 1118 | 48% | +12.9% | -0.8% | 10% | 1% | 113 / 158 | 25.8 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +25.2% | -30.4% | 2020-04-03 | 1.30 | 1118 | 48% | +12.9% | -0.8% | 10% | 1% | 113 / 158 | 25.8 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +25.8% | -31.7% | 2020-04-03 | 1.31 | 1118 | 48% | +12.9% | -0.8% | 10% | 1% | 113 / 158 | 25.8 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +26.0% | -31.9% | 2020-04-03 | 1.31 | 1118 | 48% | +12.9% | -0.8% | 10% | 1% | 113 / 158 | 25.8 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +23.3% | -29.9% | 2023-03-13 | 1.21 | 1020 | 46% | +12.7% | -1.2% | 10% | 1% | 132 / 175 | 25.7 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +27.6% | -29.9% | 2023-03-13 | 1.32 | 1020 | 46% | +12.7% | -1.2% | 10% | 1% | 132 / 175 | 25.7 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +26.3% | -26.9% | 2023-02-24 | 1.32 | 978 | 48% | +13.0% | -0.7% | 11% | 1% | 132 / 175 | 25.2 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +24.1% | -29.8% | 2023-02-24 | 1.19 | 978 | 48% | +13.0% | -0.7% | 11% | 1% | 132 / 175 | 25.2 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +26.4% | -31.0% | 2023-10-27 | 1.22 | 978 | 48% | +13.0% | -0.7% | 11% | 1% | 132 / 175 | 25.2 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +21.7% | -29.8% | 2023-02-24 | 1.18 | 978 | 48% | +13.0% | -0.7% | 11% | 1% | 132 / 175 | 25.2 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +23.1% | -29.8% | 2023-02-24 | 1.13 | 978 | 48% | +13.0% | -0.7% | 11% | 1% | 132 / 175 | 25.2 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +24.7% | -29.8% | 2023-02-24 | 1.18 | 978 | 48% | +13.0% | -0.7% | 11% | 1% | 132 / 175 | 25.2 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +24.0% | -29.0% | 2023-10-27 | 1.21 | 978 | 48% | +13.0% | -0.7% | 11% | 1% | 132 / 175 | 25.2 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +28.4% | -29.0% | 2023-10-27 | 1.31 | 978 | 48% | +13.0% | -0.7% | 11% | 1% | 132 / 175 | 25.2 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +30.7% | -30.7% | 2023-10-27 | 1.34 | 978 | 48% | +13.0% | -0.7% | 11% | 1% | 132 / 175 | 25.2 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +26.2% | -27.2% | 2023-03-13 | 1.31 | 978 | 48% | +13.0% | -0.7% | 11% | 1% | 132 / 175 | 25.2 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +27.3% | -29.0% | 2023-10-27 | 1.25 | 978 | 48% | +13.0% | -0.7% | 11% | 1% | 132 / 175 | 25.2 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +29.0% | -29.0% | 2023-10-27 | 1.30 | 978 | 48% | +13.0% | -0.7% | 11% | 1% | 132 / 175 | 25.2 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +26.3% | -29.0% | 2023-10-27 | 1.24 | 978 | 48% | +13.0% | -0.7% | 11% | 1% | 132 / 175 | 25.2 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +27.5% | -29.0% | 2023-10-27 | 1.27 | 978 | 48% | +13.0% | -0.7% | 11% | 1% | 132 / 175 | 25.2 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +28.2% | -29.0% | 2023-10-27 | 1.28 | 978 | 48% | +13.0% | -0.7% | 11% | 1% | 132 / 175 | 25.2 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +28.7% | -29.0% | 2023-10-27 | 1.30 | 978 | 48% | +13.0% | -0.7% | 11% | 1% | 132 / 175 | 25.2 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm, 2x in V windows | +29.3% | -26.9% | 2018-12-24 | 1.43 | 1262 | 48% | +14.1% | -0.8% | 11% | 1% | 119 / 162 | 30.1 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +32.0% | -30.2% | 2010-07-02 | 1.39 | 1262 | 48% | +14.1% | -0.8% | 11% | 1% | 119 / 162 | 30.1 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed [executed one close later] | +30.3% | -31.2% | 2010-07-02 | 1.33 | 1262 | 48% | +13.8% | -0.8% | 11% | 1% | 119 / 162 | 30.1 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm, 2x in V windows | +29.6% | -26.9% | 2018-12-24 | 1.42 | 1237 | 49% | +16.0% | -0.6% | 12% | 1% | 129 / 171 | 31.2 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex exogenous falls: block + leash (50-day), branded exempt | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +32.5% | -30.9% | 2010-07-02 | 1.39 | 1237 | 49% | +16.0% | -0.6% | 12% | 1% | 129 / 171 | 31.2 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm, 2x in V windows | +29.5% | -28.3% | 2018-12-24 | 1.41 | 1208 | 49% | +16.0% | -0.6% | 12% | 1% | 134 / 178 | 31.7 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; no cyclical entries while the complex is 10% under its high | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +32.4% | -31.1% | 2010-07-02 | 1.38 | 1208 | 49% | +16.0% | -0.6% | 12% | 1% | 134 / 178 | 31.7 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm, 2x in V windows | +28.7% | -29.1% | 2026-11-20 | 1.37 | 1248 | 48% | +15.5% | -0.8% | 12% | 1% | 132 / 175 | 32.3 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read) + PCB on the local tape, shock + new-high re-entry + cap max(4, 25%) | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +31.6% | -30.9% | 2010-07-02 | 1.35 | 1248 | 48% | +15.5% | -0.8% | 12% | 1% | 132 / 175 | 32.3 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +29.1% | -30.0% | 2010-07-02 | 1.34 | 1262 | 48% | +14.1% | -0.8% | 11% | 1% | 119 / 162 | 30.1 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book [executed one close later] | +28.0% | -30.1% | 2023-10-27 | 1.29 | 1262 | 48% | +13.8% | -0.8% | 11% | 1% | 119 / 162 | 30.1 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +30.3% | -30.2% | 2010-07-02 | 1.36 | 1262 | 48% | +14.1% | -0.8% | 11% | 1% | 119 / 162 | 30.1 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book [executed one close later] | +28.9% | -30.9% | 2010-07-02 | 1.31 | 1262 | 48% | +13.8% | -0.8% | 11% | 1% | 119 / 162 | 30.1 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +31.2% | -30.2% | 2010-07-02 | 1.38 | 1262 | 48% | +14.1% | -0.8% | 11% | 1% | 119 / 162 | 30.1 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book [executed one close later] | +29.8% | -31.2% | 2010-07-02 | 1.33 | 1262 | 48% | +13.8% | -0.8% | 11% | 1% | 119 / 162 | 30.1 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +31.6% | -30.2% | 2010-07-02 | 1.39 | 1262 | 48% | +14.1% | -0.8% | 11% | 1% | 119 / 162 | 30.1 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +30.3% | -31.2% | 2010-07-02 | 1.34 | 1262 | 48% | +13.8% | -0.8% | 11% | 1% | 119 / 162 | 30.1 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +22.6% | -30.7% | 2026-11-20 | 1.18 | 1119 | 48% | +13.3% | -0.8% | 10% | 1% | 135 / 178 | 29.3 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +22.1% | -28.3% | 2018-12-24 | 1.21 | 1119 | 48% | +13.3% | -0.8% | 10% | 1% | 135 / 178 | 29.3 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +21.7% | -28.2% | 2023-03-13 | 1.21 | 1121 | 47% | +11.7% | -1.0% | 9% | 0% | 126 / 168 | 27.7 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +20.1% | -48.2% | 2009-03-20 | 0.97 | 1119 | 48% | +13.3% | -0.8% | 10% | 1% | 135 / 178 | 29.3 | 48 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +29.0% | -28.6% | 2010-05-20 | 1.30 | 1119 | 48% | +13.3% | -0.8% | 10% | 1% | 135 / 178 | 29.3 | 48 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +21.2% | -34.2% | 2026-12-15 | 1.06 | 873 | 47% | +11.3% | -1.4% | 9% | 1% | 124 / 162 | 20.7 | 48 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +20.8% | -30.1% | 2023-03-13 | 1.08 | 873 | 47% | +11.3% | -1.4% | 9% | 1% | 124 / 162 | 20.7 | 48 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +20.9% | -31.2% | 2019-01-14 | 1.07 | 820 | 48% | +10.6% | -0.9% | 9% | 1% | 122 / 160 | 19.5 | 48 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +23.4% | -28.5% | 2023-03-13 | 1.19 | 984 | 49% | +15.5% | -0.3% | 12% | 2% | 153 / 197 | 28.6 | 48 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +22.9% | -27.5% | 2023-03-13 | 1.22 | 984 | 49% | +15.5% | -0.3% | 12% | 2% | 153 / 197 | 28.6 | 48 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +22.4% | -30.2% | 2023-03-13 | 1.18 | 994 | 49% | +14.2% | -0.3% | 11% | 1% | 125 / 183 | 27.0 | 48 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +20.2% | -27.2% | 2018-12-24 | 1.21 | 984 | 49% | +15.5% | -0.3% | 12% | 2% | 153 / 197 | 28.6 | 48 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +17.3% | -29.3% | 2019-02-13 | 1.10 | 984 | 49% | +15.5% | -0.3% | 12% | 2% | 153 / 197 | 28.6 | 48 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +19.2% | -31.9% | 2008-10-27 | 1.09 | 984 | 49% | +15.5% | -0.3% | 12% | 2% | 153 / 197 | 28.6 | 48 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +20.3% | -54.9% | 2008-10-27 | 0.95 | 984 | 49% | +15.5% | -0.3% | 12% | 2% | 153 / 197 | 28.6 | 48 |
| G15.U100.G67 | daily | Caution/Exit | drift | storm | +22.9% | -33.9% | 2026-11-20 | 1.14 | 1704 | 37% | +6.9% | -2.7% | 6% | 0% | 51 / 93 | 23.3 | 42 |
| G15.U100.G67 | daily | Caution/Exit | monthly EW | storm | +22.4% | -31.1% | 2026-11-20 | 1.15 | 1704 | 37% | +6.9% | -2.7% | 6% | 0% | 51 / 93 | 23.3 | 42 |
| G15.U100.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +22.4% | -28.1% | 2023-03-13 | 1.17 | 1511 | 38% | +7.3% | -2.4% | 6% | 0% | 63 / 100 | 22.3 | 42 |
| G15.U100.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +24.3% | -29.1% | 2026-11-20 | 1.20 | 992 | 44% | +11.5% | -2.2% | 10% | 1% | 103 / 145 | 21.2 | 42 |
| G15.U100.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +24.4% | -27.2% | 2023-03-13 | 1.25 | 992 | 44% | +11.5% | -2.2% | 10% | 1% | 103 / 145 | 21.2 | 42 |
| G15.U100.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.4% | -27.8% | 2011-08-22 | 1.22 | 897 | 43% | +10.2% | -2.5% | 10% | 0% | 105 / 144 | 19.2 | 42 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +25.6% | -26.3% | 2011-08-22 | 1.24 | 814 | 48% | +15.0% | -0.7% | 12% | 1% | 132 / 177 | 21.2 | 42 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +25.5% | -25.8% | 2011-08-22 | 1.29 | 814 | 48% | +15.0% | -0.7% | 12% | 1% | 132 / 177 | 21.2 | 42 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +24.6% | -25.4% | 2023-02-24 | 1.24 | 814 | 50% | +14.9% | -0.3% | 12% | 2% | 132 / 177 | 21.2 | 42 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.8% | -27.1% | 2011-08-22 | 1.23 | 774 | 46% | +11.9% | -1.8% | 11% | 0% | 124 / 166 | 19.0 | 42 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +22.4% | -25.2% | 2018-12-24 | 1.28 | 814 | 48% | +15.0% | -0.7% | 12% | 1% | 132 / 177 | 21.2 | 42 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +19.1% | -29.6% | 2019-02-13 | 1.16 | 814 | 48% | +15.0% | -0.7% | 12% | 1% | 132 / 177 | 21.2 | 42 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.8% | -28.5% | 2022-03-08 | 1.19 | 814 | 48% | +15.0% | -0.7% | 12% | 1% | 132 / 177 | 21.2 | 42 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +23.5% | -48.6% | 2009-03-20 | 1.05 | 814 | 48% | +15.0% | -0.7% | 12% | 1% | 132 / 177 | 21.2 | 42 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +27.6% | -25.7% | 2011-08-22 | 1.37 | 1081 | 48% | +15.9% | -0.7% | 12% | 1% | 117 / 162 | 25.8 | 42 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +26.7% | -24.6% | 2025-04-07 | 1.32 | 1081 | 49% | +15.5% | -0.6% | 12% | 1% | 117 / 162 | 25.8 | 42 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +35.2% | -31.1% | 2023-10-27 | 1.42 | 1081 | 48% | +15.9% | -0.7% | 12% | 1% | 117 / 162 | 25.8 | 42 |
| G15.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +32.8% | -32.6% | 2023-10-27 | 1.35 | 1081 | 49% | +15.5% | -0.6% | 12% | 1% | 117 / 162 | 25.8 | 42 |
| G15.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +25.4% | -28.2% | 2026-11-20 | 1.23 | 939 | 48% | +14.8% | -0.8% | 12% | 1% | 133 / 178 | 24.6 | 42 |
| G15.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +25.0% | -25.9% | 2023-03-13 | 1.27 | 939 | 48% | +14.8% | -0.8% | 12% | 1% | 133 / 178 | 24.6 | 42 |
| G15.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +24.3% | -26.6% | 2023-03-13 | 1.25 | 957 | 46% | +12.4% | -1.8% | 11% | 0% | 121 / 163 | 23.0 | 42 |
| G15.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +23.2% | -30.4% | 2026-12-15 | 1.10 | 763 | 47% | +12.0% | -1.2% | 10% | 1% | 118 / 159 | 17.8 | 42 |
| G15.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +22.8% | -29.4% | 2011-11-25 | 1.12 | 763 | 47% | +12.0% | -1.2% | 10% | 1% | 118 / 159 | 17.8 | 42 |
| G15.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +22.9% | -32.3% | 2011-11-25 | 1.14 | 708 | 48% | +11.1% | -1.1% | 10% | 1% | 118 / 158 | 16.5 | 42 |
| G15.U100.G67 | month-end | Caution/Exit | drift | storm | +25.5% | -27.4% | 2023-03-13 | 1.21 | 836 | 50% | +17.3% | +0.0% | 13% | 2% | 151 / 196 | 24.5 | 42 |
| G15.U100.G67 | month-end | Caution/Exit | monthly EW | storm | +24.9% | -26.2% | 2023-03-13 | 1.24 | 836 | 50% | +17.3% | +0.0% | 13% | 2% | 151 / 196 | 24.5 | 42 |
| G15.U100.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +25.4% | -28.8% | 2023-03-13 | 1.24 | 852 | 49% | +15.4% | +0.0% | 12% | 1% | 123 / 179 | 22.9 | 42 |
| G15.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +22.1% | -27.8% | 2018-12-24 | 1.24 | 836 | 50% | +17.3% | +0.0% | 13% | 2% | 151 / 196 | 24.5 | 42 |
| G15.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +19.0% | -32.0% | 2019-02-13 | 1.14 | 836 | 50% | +17.3% | +0.0% | 13% | 2% | 151 / 196 | 24.5 | 42 |
| G15.U100.G67 | month-end | Caution/Exit | monthly EW | trend half | +21.4% | -29.8% | 2008-10-27 | 1.15 | 836 | 50% | +17.3% | +0.0% | 13% | 2% | 151 / 196 | 24.5 | 42 |
| G15.U100.G67 | month-end | Caution/Exit | monthly EW | none | +23.1% | -52.4% | 2008-10-27 | 1.01 | 836 | 50% | +17.3% | +0.0% | 13% | 2% | 151 / 196 | 24.5 | 42 |
| G10.Q75.G67 | daily | Caution/Exit | drift | storm | +21.9% | -36.1% | 2026-11-25 | 1.10 | 1442 | 37% | +6.7% | -2.5% | 7% | 0% | 56 / 94 | 20.1 | 33 |
| G10.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +21.5% | -33.2% | 2026-11-25 | 1.11 | 1442 | 37% | +6.7% | -2.5% | 7% | 0% | 56 / 94 | 20.1 | 33 |
| G10.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +22.1% | -31.4% | 2011-10-04 | 1.13 | 1272 | 39% | +7.1% | -2.2% | 7% | 0% | 73 / 102 | 19.1 | 33 |
| G10.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +24.5% | -32.4% | 2023-02-22 | 1.20 | 830 | 44% | +11.5% | -2.1% | 10% | 0% | 99 / 140 | 17.2 | 33 |
| G10.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +23.9% | -31.6% | 2023-02-24 | 1.22 | 830 | 44% | +11.5% | -2.1% | 10% | 0% | 99 / 140 | 17.2 | 33 |
| G10.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.9% | -31.4% | 2023-02-24 | 1.17 | 744 | 43% | +9.5% | -2.5% | 9% | 0% | 99 / 139 | 15.5 | 33 |
| G10.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +24.0% | -30.0% | 2023-02-24 | 1.18 | 693 | 47% | +14.0% | -1.0% | 11% | 2% | 127 / 169 | 17.3 | 33 |
| G10.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +23.7% | -29.1% | 2023-02-24 | 1.21 | 693 | 47% | +14.0% | -1.0% | 11% | 2% | 127 / 169 | 17.3 | 33 |
| G10.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +22.7% | -30.1% | 2023-02-24 | 1.16 | 693 | 47% | +13.8% | -1.9% | 12% | 2% | 127 / 169 | 17.3 | 33 |
| G10.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.5% | -29.2% | 2023-02-24 | 1.18 | 645 | 45% | +11.4% | -2.1% | 10% | 1% | 121 / 161 | 15.3 | 33 |
| G10.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +21.2% | -29.1% | 2023-02-24 | 1.20 | 693 | 47% | +14.0% | -1.0% | 11% | 2% | 127 / 169 | 17.3 | 33 |
| G10.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +18.4% | -32.7% | 2019-03-04 | 1.11 | 693 | 47% | +14.0% | -1.0% | 11% | 2% | 127 / 169 | 17.3 | 33 |
| G10.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.0% | -31.1% | 2022-02-22 | 1.14 | 693 | 47% | +14.0% | -1.0% | 11% | 2% | 127 / 169 | 17.3 | 33 |
| G10.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +22.9% | -45.7% | 2009-03-20 | 1.04 | 693 | 47% | +14.0% | -1.0% | 11% | 2% | 127 / 169 | 17.3 | 33 |
| G10.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +27.5% | -29.4% | 2011-10-03 | 1.36 | 975 | 48% | +15.6% | -0.6% | 11% | 1% | 112 / 157 | 22.6 | 33 |
| G10.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +26.7% | -28.2% | 2018-12-24 | 1.32 | 975 | 48% | +15.1% | -1.1% | 12% | 1% | 112 / 157 | 22.6 | 33 |
| G10.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +34.2% | -30.0% | 2023-10-26 | 1.40 | 975 | 48% | +15.6% | -0.6% | 11% | 1% | 112 / 157 | 22.6 | 33 |
| G10.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +32.2% | -31.0% | 2023-10-26 | 1.33 | 975 | 48% | +15.1% | -1.1% | 12% | 1% | 112 / 157 | 22.6 | 33 |
| G10.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +24.2% | -29.0% | 2018-12-24 | 1.19 | 840 | 46% | +13.4% | -1.6% | 11% | 2% | 128 / 172 | 21.3 | 33 |
| G10.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +23.8% | -28.3% | 2018-12-24 | 1.22 | 840 | 46% | +13.4% | -1.6% | 11% | 2% | 128 / 172 | 21.3 | 33 |
| G10.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +23.7% | -31.6% | 2011-10-04 | 1.22 | 838 | 45% | +11.7% | -1.7% | 10% | 0% | 122 / 162 | 20.0 | 33 |
| G10.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +21.8% | -33.0% | 2011-12-19 | 1.02 | 643 | 47% | +11.8% | -1.2% | 10% | 1% | 120 / 161 | 15.3 | 33 |
| G10.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +21.7% | -32.9% | 2011-12-19 | 1.05 | 643 | 47% | +11.8% | -1.2% | 10% | 1% | 120 / 161 | 15.3 | 33 |
| G10.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +21.5% | -32.6% | 2011-11-25 | 1.03 | 605 | 48% | +10.9% | -0.9% | 10% | 1% | 123 / 159 | 14.4 | 33 |
| G10.Q75.G67 | month-end | Caution/Exit | drift | storm | +24.9% | -29.7% | 2023-03-13 | 1.21 | 733 | 48% | +15.9% | -0.7% | 11% | 2% | 152 / 192 | 20.9 | 33 |
| G10.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +24.3% | -28.5% | 2023-03-13 | 1.23 | 733 | 48% | +15.9% | -0.7% | 11% | 2% | 152 / 192 | 20.9 | 33 |
| G10.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +24.6% | -31.8% | 2023-03-13 | 1.21 | 740 | 48% | +14.4% | -0.7% | 11% | 1% | 124 / 178 | 19.7 | 33 |
| G10.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +21.5% | -27.3% | 2023-03-13 | 1.22 | 733 | 48% | +15.9% | -0.7% | 11% | 2% | 152 / 192 | 20.9 | 33 |
| G10.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.4% | -30.5% | 2019-02-13 | 1.11 | 733 | 48% | +15.9% | -0.7% | 11% | 2% | 152 / 192 | 20.9 | 33 |
| G10.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +20.3% | -32.1% | 2008-10-27 | 1.10 | 733 | 48% | +15.9% | -0.7% | 11% | 2% | 152 / 192 | 20.9 | 33 |
| G10.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +21.6% | -55.2% | 2008-10-27 | 0.97 | 733 | 48% | +15.9% | -0.7% | 11% | 2% | 152 / 192 | 20.9 | 33 |
| G10.U100.G67 | daily | Caution/Exit | drift | storm | +25.3% | -33.3% | 2026-11-25 | 1.18 | 1219 | 36% | +7.4% | -2.8% | 7% | 0% | 51 / 94 | 16.8 | 29 |
| G10.U100.G67 | daily | Caution/Exit | monthly EW | storm | +25.0% | -30.6% | 2023-03-13 | 1.20 | 1219 | 36% | +7.4% | -2.8% | 7% | 0% | 51 / 94 | 16.8 | 29 |
| G10.U100.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +24.9% | -31.2% | 2023-03-13 | 1.21 | 1070 | 38% | +7.8% | -2.5% | 7% | 0% | 67 / 101 | 16.0 | 29 |
| G10.U100.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +26.7% | -30.8% | 2023-03-13 | 1.24 | 703 | 44% | +12.5% | -2.2% | 11% | 1% | 102 / 145 | 15.1 | 29 |
| G10.U100.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.8% | -30.2% | 2023-03-13 | 1.28 | 703 | 44% | +12.5% | -2.2% | 11% | 1% | 102 / 145 | 15.1 | 29 |
| G10.U100.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.2% | -30.3% | 2023-03-13 | 1.23 | 628 | 43% | +10.5% | -3.4% | 11% | 0% | 102 / 143 | 13.5 | 29 |
| G10.U100.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.3% | -28.6% | 2023-02-24 | 1.25 | 582 | 50% | +16.5% | -0.2% | 13% | 2% | 132 / 177 | 15.3 | 29 |
| G10.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.3% | -27.9% | 2023-02-24 | 1.29 | 582 | 50% | +16.5% | -0.2% | 13% | 2% | 132 / 177 | 15.3 | 29 |
| G10.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +25.8% | -29.3% | 2023-03-13 | 1.22 | 582 | 50% | +16.4% | -0.1% | 13% | 2% | 132 / 177 | 15.3 | 29 |
| G10.U100.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.4% | -28.8% | 2023-02-24 | 1.22 | 546 | 46% | +12.3% | -1.9% | 12% | 1% | 126 / 164 | 13.4 | 29 |
| G10.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.0% | -27.9% | 2023-02-24 | 1.28 | 582 | 50% | +16.5% | -0.2% | 13% | 2% | 132 / 177 | 15.3 | 29 |
| G10.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.6% | -32.7% | 2019-03-06 | 1.17 | 582 | 50% | +16.5% | -0.2% | 13% | 2% | 132 / 177 | 15.3 | 29 |
| G10.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +24.0% | -30.3% | 2022-02-23 | 1.22 | 582 | 50% | +16.5% | -0.2% | 13% | 2% | 132 / 177 | 15.3 | 29 |
| G10.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +26.4% | -45.3% | 2009-03-20 | 1.11 | 582 | 50% | +16.5% | -0.2% | 13% | 2% | 132 / 177 | 15.3 | 29 |
| G10.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +30.2% | -25.5% | 2011-11-25 | 1.40 | 857 | 50% | +17.6% | +0.0% | 13% | 1% | 118 / 161 | 20.5 | 29 |
| G10.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +28.7% | -25.7% | 2023-03-13 | 1.33 | 857 | 50% | +17.1% | +0.0% | 13% | 1% | 118 / 161 | 20.5 | 29 |
| G10.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +37.5% | -29.3% | 2023-10-26 | 1.45 | 857 | 50% | +17.6% | +0.0% | 13% | 1% | 118 / 161 | 20.5 | 29 |
| G10.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +34.9% | -30.9% | 2023-10-26 | 1.36 | 857 | 50% | +17.1% | +0.0% | 13% | 1% | 118 / 161 | 20.5 | 29 |
| G10.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +26.9% | -28.0% | 2023-03-13 | 1.24 | 683 | 48% | +16.1% | -0.9% | 13% | 2% | 134 / 179 | 18.2 | 29 |
| G10.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +26.7% | -26.9% | 2023-03-13 | 1.28 | 683 | 48% | +16.1% | -0.9% | 13% | 2% | 134 / 179 | 18.2 | 29 |
| G10.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -28.5% | 2023-03-13 | 1.25 | 695 | 45% | +13.0% | -2.0% | 12% | 0% | 124 / 164 | 16.9 | 29 |
| G10.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.3% | -30.2% | 2011-11-25 | 1.09 | 531 | 48% | +13.7% | -0.7% | 11% | 1% | 126 / 164 | 13.0 | 29 |
| G10.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.3% | -29.8% | 2011-11-25 | 1.12 | 531 | 48% | +13.7% | -0.7% | 11% | 1% | 126 / 164 | 13.0 | 29 |
| G10.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.6% | -32.1% | 2011-11-25 | 1.08 | 494 | 49% | +12.1% | -0.6% | 11% | 1% | 126 / 162 | 12.0 | 29 |
| G10.U100.G67 | month-end | Caution/Exit | drift | storm | +27.3% | -28.6% | 2023-03-13 | 1.24 | 602 | 49% | +18.7% | -0.2% | 13% | 1% | 152 / 198 | 17.9 | 29 |
| G10.U100.G67 | month-end | Caution/Exit | monthly EW | storm | +26.6% | -27.2% | 2023-03-13 | 1.27 | 602 | 49% | +18.7% | -0.2% | 13% | 1% | 152 / 198 | 17.9 | 29 |
| G10.U100.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +26.4% | -30.7% | 2023-03-13 | 1.24 | 617 | 48% | +15.9% | -0.5% | 12% | 1% | 123 / 178 | 16.5 | 29 |
| G10.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.5% | -26.8% | 2018-12-24 | 1.26 | 602 | 49% | +18.7% | -0.2% | 13% | 1% | 152 / 198 | 17.9 | 29 |
| G10.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.0% | -32.6% | 2019-03-06 | 1.15 | 602 | 49% | +18.7% | -0.2% | 13% | 1% | 152 / 198 | 17.9 | 29 |
| G10.U100.G67 | month-end | Caution/Exit | monthly EW | trend half | +23.3% | -30.9% | 2022-02-23 | 1.19 | 602 | 49% | +18.7% | -0.2% | 13% | 1% | 152 / 198 | 17.9 | 29 |
| G10.U100.G67 | month-end | Caution/Exit | monthly EW | none | +25.6% | -52.5% | 2008-10-27 | 1.08 | 602 | 49% | +18.7% | -0.2% | 13% | 1% | 152 / 198 | 17.9 | 29 |
| G9.Q75.G67 | daily | Caution/Exit | drift | storm | +22.0% | -36.3% | 2026-11-25 | 1.09 | 1339 | 36% | +7.0% | -2.5% | 7% | 0% | 58 / 96 | 18.9 | 30 |
| G9.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +21.6% | -33.9% | 2026-11-25 | 1.10 | 1339 | 36% | +7.0% | -2.5% | 7% | 0% | 58 / 96 | 18.9 | 30 |
| G9.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +21.9% | -31.2% | 2011-10-04 | 1.11 | 1183 | 38% | +7.3% | -2.2% | 7% | 0% | 75 / 103 | 18.0 | 30 |
| G9.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +24.5% | -32.5% | 2023-03-13 | 1.19 | 775 | 44% | +11.5% | -2.2% | 10% | 1% | 100 / 140 | 16.0 | 30 |
| G9.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +24.0% | -31.7% | 2023-03-13 | 1.21 | 775 | 44% | +11.5% | -2.2% | 10% | 1% | 100 / 140 | 16.0 | 30 |
| G9.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.4% | -31.9% | 2023-03-13 | 1.14 | 696 | 43% | +9.5% | -2.8% | 9% | 0% | 99 / 138 | 14.4 | 30 |
| G9.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +24.6% | -29.9% | 2023-02-24 | 1.19 | 646 | 49% | +14.6% | -0.5% | 12% | 2% | 128 / 170 | 16.2 | 30 |
| G9.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +24.2% | -29.1% | 2023-02-24 | 1.22 | 646 | 49% | +14.6% | -0.5% | 12% | 2% | 128 / 170 | 16.2 | 30 |
| G9.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +22.6% | -29.5% | 2023-03-13 | 1.14 | 646 | 48% | +14.4% | -1.2% | 12% | 2% | 128 / 170 | 16.2 | 30 |
| G9.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.4% | -29.5% | 2023-02-24 | 1.14 | 602 | 46% | +11.5% | -1.7% | 11% | 1% | 120 / 160 | 14.3 | 30 |
| G9.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +21.5% | -29.1% | 2023-02-24 | 1.22 | 646 | 49% | +14.6% | -0.5% | 12% | 2% | 128 / 170 | 16.2 | 30 |
| G9.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +18.5% | -32.7% | 2019-03-04 | 1.11 | 646 | 49% | +14.6% | -0.5% | 12% | 2% | 128 / 170 | 16.2 | 30 |
| G9.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +21.4% | -31.1% | 2022-02-23 | 1.15 | 646 | 49% | +14.6% | -0.5% | 12% | 2% | 128 / 170 | 16.2 | 30 |
| G9.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +23.1% | -46.9% | 2009-03-20 | 1.03 | 646 | 49% | +14.6% | -0.5% | 12% | 2% | 128 / 170 | 16.2 | 30 |
| G9.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +28.0% | -27.7% | 2011-10-03 | 1.37 | 929 | 49% | +16.0% | -0.3% | 12% | 1% | 113 / 157 | 21.5 | 30 |
| G9.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +26.5% | -28.2% | 2018-12-24 | 1.30 | 929 | 49% | +15.4% | -0.8% | 12% | 1% | 113 / 157 | 21.5 | 30 |
| G9.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +34.6% | -32.0% | 2023-10-26 | 1.41 | 929 | 49% | +16.0% | -0.3% | 12% | 1% | 113 / 157 | 21.5 | 30 |
| G9.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +32.0% | -32.7% | 2023-10-26 | 1.32 | 929 | 49% | +15.4% | -0.8% | 12% | 1% | 113 / 157 | 21.5 | 30 |
| G9.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +24.5% | -29.1% | 2018-12-24 | 1.19 | 788 | 47% | +14.0% | -1.4% | 12% | 2% | 128 / 173 | 20.1 | 30 |
| G9.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +23.9% | -28.5% | 2018-12-24 | 1.22 | 788 | 47% | +14.0% | -1.4% | 12% | 2% | 128 / 173 | 20.1 | 30 |
| G9.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +23.2% | -30.7% | 2011-10-04 | 1.19 | 790 | 46% | +11.9% | -2.1% | 10% | 1% | 120 / 161 | 18.8 | 30 |
| G9.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +21.7% | -32.6% | 2023-10-30 | 1.00 | 595 | 47% | +12.1% | -0.9% | 10% | 1% | 120 / 160 | 14.1 | 30 |
| G9.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +21.6% | -31.9% | 2023-10-30 | 1.03 | 595 | 47% | +12.1% | -0.9% | 10% | 1% | 120 / 160 | 14.1 | 30 |
| G9.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +20.9% | -32.3% | 2011-11-25 | 0.99 | 563 | 48% | +11.0% | -0.7% | 9% | 1% | 120 / 158 | 13.3 | 30 |
| G9.Q75.G67 | month-end | Caution/Exit | drift | storm | +25.6% | -29.9% | 2023-03-13 | 1.22 | 683 | 49% | +16.7% | -0.5% | 12% | 2% | 152 / 193 | 19.9 | 30 |
| G9.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +24.8% | -28.6% | 2023-03-13 | 1.25 | 683 | 49% | +16.7% | -0.5% | 12% | 2% | 152 / 193 | 19.9 | 30 |
| G9.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +24.9% | -32.2% | 2023-03-13 | 1.21 | 692 | 48% | +14.9% | -0.7% | 12% | 1% | 123 / 178 | 18.5 | 30 |
| G9.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +21.7% | -28.2% | 2018-12-24 | 1.22 | 683 | 49% | +16.7% | -0.5% | 12% | 2% | 152 / 193 | 19.9 | 30 |
| G9.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.4% | -31.1% | 2019-02-13 | 1.10 | 683 | 49% | +16.7% | -0.5% | 12% | 2% | 152 / 193 | 19.9 | 30 |
| G9.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +20.4% | -35.8% | 2022-06-14 | 1.10 | 683 | 49% | +16.7% | -0.5% | 12% | 2% | 152 / 193 | 19.9 | 30 |
| G9.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +21.8% | -53.8% | 2008-10-27 | 0.98 | 683 | 49% | +16.7% | -0.5% | 12% | 2% | 152 / 193 | 19.9 | 30 |
| G9.U100.G67 | daily | Caution/Exit | drift | storm | +26.1% | -35.6% | 2026-11-25 | 1.20 | 1144 | 36% | +7.5% | -2.9% | 7% | 0% | 52 / 94 | 15.9 | 26 |
| G9.U100.G67 | daily | Caution/Exit | monthly EW | storm | +25.8% | -32.9% | 2026-11-25 | 1.22 | 1144 | 36% | +7.5% | -2.9% | 7% | 0% | 52 / 94 | 15.9 | 26 |
| G9.U100.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +26.0% | -30.1% | 2023-03-13 | 1.24 | 999 | 38% | +8.0% | -2.5% | 7% | 0% | 69 / 102 | 15.1 | 26 |
| G9.U100.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +27.2% | -29.5% | 2023-03-13 | 1.24 | 650 | 44% | +12.5% | -2.1% | 12% | 1% | 102 / 145 | 13.9 | 26 |
| G9.U100.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.4% | -28.9% | 2023-03-13 | 1.28 | 650 | 44% | +12.5% | -2.1% | 12% | 1% | 102 / 145 | 13.9 | 26 |
| G9.U100.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.4% | -29.0% | 2023-03-13 | 1.22 | 578 | 43% | +10.8% | -3.0% | 11% | 0% | 102 / 144 | 12.5 | 26 |
| G9.U100.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +28.0% | -28.3% | 2023-02-22 | 1.27 | 540 | 50% | +17.0% | +0.0% | 14% | 2% | 134 / 178 | 14.3 | 26 |
| G9.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +28.0% | -27.6% | 2023-02-24 | 1.31 | 540 | 50% | +17.0% | +0.0% | 14% | 2% | 134 / 178 | 14.3 | 26 |
| G9.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +26.7% | -29.1% | 2023-03-13 | 1.25 | 540 | 51% | +17.0% | +0.6% | 14% | 2% | 134 / 178 | 14.3 | 26 |
| G9.U100.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.4% | -29.0% | 2023-02-24 | 1.17 | 502 | 46% | +12.5% | -1.8% | 13% | 1% | 127 / 165 | 12.4 | 26 |
| G9.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.4% | -27.6% | 2023-02-24 | 1.29 | 540 | 50% | +17.0% | +0.0% | 14% | 2% | 134 / 178 | 14.3 | 26 |
| G9.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.7% | -32.6% | 2019-03-06 | 1.16 | 540 | 50% | +17.0% | +0.0% | 14% | 2% | 134 / 178 | 14.3 | 26 |
| G9.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +24.4% | -29.8% | 2022-02-23 | 1.23 | 540 | 50% | +17.0% | +0.0% | 14% | 2% | 134 / 178 | 14.3 | 26 |
| G9.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +27.2% | -44.8% | 2009-03-20 | 1.13 | 540 | 50% | +17.0% | +0.0% | 14% | 2% | 134 / 178 | 14.3 | 26 |
| G9.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +31.1% | -25.5% | 2011-11-25 | 1.43 | 814 | 50% | +18.0% | +0.0% | 13% | 1% | 118 / 160 | 19.4 | 26 |
| G9.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +29.8% | -26.3% | 2023-03-13 | 1.37 | 814 | 50% | +17.5% | +0.2% | 13% | 1% | 118 / 160 | 19.4 | 26 |
| G9.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +38.0% | -29.6% | 2023-10-26 | 1.47 | 814 | 50% | +18.0% | +0.0% | 13% | 1% | 118 / 160 | 19.4 | 26 |
| G9.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +35.8% | -31.2% | 2023-10-26 | 1.39 | 814 | 50% | +17.5% | +0.2% | 13% | 1% | 118 / 160 | 19.4 | 26 |
| G9.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.5% | -27.7% | 2023-03-13 | 1.26 | 644 | 48% | +16.5% | -0.9% | 14% | 2% | 133 / 180 | 17.2 | 26 |
| G9.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.1% | -26.9% | 2023-03-13 | 1.29 | 644 | 48% | +16.5% | -0.9% | 14% | 2% | 133 / 180 | 17.2 | 26 |
| G9.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.9% | -28.1% | 2023-02-24 | 1.25 | 654 | 46% | +13.3% | -2.1% | 12% | 1% | 122 / 164 | 15.9 | 26 |
| G9.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.2% | -28.9% | 2026-11-23 | 1.10 | 493 | 48% | +13.9% | -0.8% | 11% | 1% | 124 / 164 | 12.0 | 26 |
| G9.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +25.3% | -28.7% | 2023-03-13 | 1.13 | 493 | 48% | +13.9% | -0.8% | 11% | 1% | 124 / 164 | 12.0 | 26 |
| G9.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +24.7% | -30.6% | 2011-11-25 | 1.11 | 460 | 48% | +12.3% | -0.9% | 11% | 1% | 125 / 161 | 11.2 | 26 |
| G9.U100.G67 | month-end | Caution/Exit | drift | storm | +27.6% | -28.5% | 2023-03-13 | 1.24 | 568 | 48% | +18.9% | -0.7% | 14% | 2% | 151 / 197 | 16.9 | 26 |
| G9.U100.G67 | month-end | Caution/Exit | monthly EW | storm | +26.8% | -26.9% | 2023-03-13 | 1.26 | 568 | 48% | +18.9% | -0.7% | 14% | 2% | 151 / 197 | 16.9 | 26 |
| G9.U100.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +26.5% | -30.9% | 2023-03-13 | 1.24 | 580 | 47% | +16.1% | -0.8% | 13% | 1% | 123 / 177 | 15.5 | 26 |
| G9.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +23.5% | -26.8% | 2018-12-24 | 1.26 | 568 | 48% | +18.9% | -0.7% | 14% | 2% | 151 / 197 | 16.9 | 26 |
| G9.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.0% | -32.5% | 2019-02-13 | 1.14 | 568 | 48% | +18.9% | -0.7% | 14% | 2% | 151 / 197 | 16.9 | 26 |
| G9.U100.G67 | month-end | Caution/Exit | monthly EW | trend half | +22.6% | -36.0% | 2022-06-14 | 1.15 | 568 | 48% | +18.9% | -0.7% | 14% | 2% | 151 / 197 | 16.9 | 26 |
| G9.U100.G67 | month-end | Caution/Exit | monthly EW | none | +24.5% | -51.7% | 2008-10-27 | 1.03 | 568 | 48% | +18.9% | -0.7% | 14% | 2% | 151 / 197 | 16.9 | 26 |
| G8.Q75.G67 | daily | Caution/Exit | drift | storm | +21.4% | -38.6% | 2026-11-20 | 1.06 | 1242 | 36% | +6.7% | -2.7% | 7% | 0% | 56 / 94 | 17.6 | 27 |
| G8.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +21.1% | -36.1% | 2026-11-20 | 1.07 | 1242 | 36% | +6.7% | -2.7% | 7% | 0% | 56 / 94 | 17.6 | 27 |
| G8.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +21.2% | -33.4% | 2026-11-20 | 1.08 | 1096 | 38% | +7.0% | -2.4% | 7% | 0% | 72 / 102 | 16.9 | 27 |
| G8.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +24.5% | -32.7% | 2023-03-13 | 1.17 | 704 | 43% | +11.4% | -2.7% | 10% | 1% | 99 / 138 | 14.9 | 27 |
| G8.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +23.9% | -31.7% | 2023-03-13 | 1.19 | 704 | 43% | +11.4% | -2.7% | 10% | 1% | 99 / 138 | 14.9 | 27 |
| G8.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.4% | -31.6% | 2023-03-13 | 1.13 | 631 | 42% | +9.4% | -3.6% | 9% | 0% | 99 / 136 | 13.2 | 27 |
| G8.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +24.3% | -30.3% | 2023-02-24 | 1.16 | 585 | 48% | +14.3% | -0.9% | 12% | 2% | 123 / 166 | 14.9 | 27 |
| G8.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +24.0% | -29.3% | 2023-02-24 | 1.20 | 585 | 48% | +14.3% | -0.9% | 12% | 2% | 123 / 166 | 14.9 | 27 |
| G8.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +23.5% | -30.2% | 2023-03-13 | 1.17 | 585 | 47% | +14.1% | -2.1% | 12% | 2% | 123 / 166 | 14.9 | 27 |
| G8.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +22.0% | -30.7% | 2023-02-24 | 1.10 | 541 | 45% | +11.0% | -2.7% | 11% | 1% | 115 / 156 | 13.0 | 27 |
| G8.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +21.3% | -29.3% | 2023-02-24 | 1.19 | 585 | 48% | +14.3% | -0.9% | 12% | 2% | 123 / 166 | 14.9 | 27 |
| G8.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +18.5% | -33.9% | 2019-03-04 | 1.09 | 585 | 48% | +14.3% | -0.9% | 12% | 2% | 123 / 166 | 14.9 | 27 |
| G8.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +20.3% | -34.8% | 2022-10-12 | 1.10 | 585 | 48% | +14.3% | -0.9% | 12% | 2% | 123 / 166 | 14.9 | 27 |
| G8.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +21.1% | -46.7% | 2009-07-10 | 0.98 | 585 | 48% | +14.3% | -0.9% | 12% | 2% | 123 / 166 | 14.9 | 27 |
| G8.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +27.6% | -28.7% | 2011-10-03 | 1.34 | 860 | 49% | +16.0% | -0.7% | 12% | 1% | 110 / 154 | 20.4 | 27 |
| G8.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +27.2% | -27.8% | 2025-04-07 | 1.32 | 860 | 48% | +15.5% | -1.1% | 13% | 1% | 110 / 154 | 20.4 | 27 |
| G8.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +33.7% | -31.6% | 2023-10-26 | 1.36 | 860 | 49% | +16.0% | -0.7% | 12% | 1% | 110 / 154 | 20.4 | 27 |
| G8.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +32.2% | -32.1% | 2023-10-26 | 1.32 | 860 | 48% | +15.5% | -1.1% | 13% | 1% | 110 / 154 | 20.4 | 27 |
| G8.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +24.3% | -30.8% | 2026-11-20 | 1.17 | 725 | 46% | +13.8% | -2.5% | 12% | 2% | 124 / 170 | 18.7 | 27 |
| G8.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +23.7% | -29.3% | 2023-03-13 | 1.20 | 725 | 46% | +13.8% | -2.5% | 12% | 2% | 124 / 170 | 18.7 | 27 |
| G8.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +22.5% | -31.2% | 2011-10-04 | 1.16 | 725 | 44% | +11.5% | -2.6% | 10% | 1% | 116 / 159 | 17.4 | 27 |
| G8.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +22.4% | -34.4% | 2023-10-26 | 1.01 | 539 | 45% | +12.4% | -2.3% | 10% | 1% | 118 / 160 | 13.0 | 27 |
| G8.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +22.4% | -33.7% | 2023-10-26 | 1.04 | 539 | 45% | +12.4% | -2.3% | 10% | 1% | 118 / 160 | 13.0 | 27 |
| G8.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +21.6% | -31.7% | 2023-03-13 | 1.00 | 509 | 47% | +11.3% | -1.8% | 10% | 1% | 119 / 157 | 12.2 | 27 |
| G8.Q75.G67 | month-end | Caution/Exit | drift | storm | +26.2% | -30.4% | 2023-03-13 | 1.23 | 634 | 48% | +16.8% | -0.9% | 12% | 2% | 151 / 191 | 18.2 | 27 |
| G8.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +25.5% | -29.0% | 2023-03-13 | 1.26 | 634 | 48% | +16.8% | -0.9% | 12% | 2% | 151 / 191 | 18.2 | 27 |
| G8.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +25.0% | -32.9% | 2023-03-13 | 1.21 | 640 | 47% | +14.8% | -1.0% | 11% | 2% | 123 / 176 | 17.0 | 27 |
| G8.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +22.3% | -28.8% | 2018-12-24 | 1.24 | 634 | 48% | +16.8% | -0.9% | 12% | 2% | 151 / 191 | 18.2 | 27 |
| G8.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.9% | -31.9% | 2019-02-21 | 1.11 | 634 | 48% | +16.8% | -0.9% | 12% | 2% | 151 / 191 | 18.2 | 27 |
| G8.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +21.0% | -36.1% | 2022-06-14 | 1.11 | 634 | 48% | +16.8% | -0.9% | 12% | 2% | 151 / 191 | 18.2 | 27 |
| G8.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +22.3% | -54.5% | 2008-10-27 | 0.99 | 634 | 48% | +16.8% | -0.9% | 12% | 2% | 151 / 191 | 18.2 | 27 |
| G8.U100.G67 | daily | Caution/Exit | drift | storm | +26.1% | -36.8% | 2026-11-25 | 1.19 | 1068 | 36% | +7.4% | -2.9% | 7% | 0% | 51 / 93 | 14.9 | 24 |
| G8.U100.G67 | daily | Caution/Exit | monthly EW | storm | +25.9% | -34.3% | 2026-11-25 | 1.21 | 1068 | 36% | +7.4% | -2.9% | 7% | 0% | 51 / 93 | 14.9 | 24 |
| G8.U100.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.4% | -31.9% | 2023-03-13 | 1.20 | 934 | 38% | +7.8% | -2.7% | 7% | 0% | 68 / 100 | 14.1 | 24 |
| G8.U100.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +25.7% | -31.1% | 2023-03-13 | 1.16 | 594 | 43% | +12.2% | -2.4% | 12% | 1% | 101 / 143 | 12.9 | 24 |
| G8.U100.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +26.1% | -30.7% | 2023-03-13 | 1.21 | 594 | 43% | +12.2% | -2.4% | 12% | 1% | 101 / 143 | 12.9 | 24 |
| G8.U100.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.0% | -31.1% | 2020-04-09 | 1.10 | 525 | 42% | +10.7% | -3.9% | 11% | 0% | 101 / 142 | 11.5 | 24 |
| G8.U100.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.8% | -29.5% | 2023-02-24 | 1.25 | 495 | 50% | +16.9% | -0.2% | 14% | 2% | 132 / 175 | 13.2 | 24 |
| G8.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.8% | -29.0% | 2023-02-24 | 1.29 | 495 | 50% | +16.9% | -0.2% | 14% | 2% | 132 / 175 | 13.2 | 24 |
| G8.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm [executed one close later] | +26.6% | -29.3% | 2023-03-13 | 1.23 | 495 | 50% | +16.9% | -0.1% | 14% | 2% | 132 / 175 | 13.2 | 24 |
| G8.U100.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +23.8% | -31.2% | 2023-02-24 | 1.13 | 456 | 46% | +12.4% | -2.0% | 13% | 1% | 122 / 163 | 11.4 | 24 |
| G8.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +24.3% | -29.0% | 2023-02-24 | 1.27 | 495 | 50% | +16.9% | -0.2% | 14% | 2% | 132 / 175 | 13.2 | 24 |
| G8.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.4% | -32.2% | 2019-03-06 | 1.14 | 495 | 50% | +16.9% | -0.2% | 14% | 2% | 132 / 175 | 13.2 | 24 |
| G8.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +23.5% | -34.5% | 2022-10-12 | 1.18 | 495 | 50% | +16.9% | -0.2% | 14% | 2% | 132 / 175 | 13.2 | 24 |
| G8.U100.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +25.2% | -46.7% | 2009-11-03 | 1.07 | 495 | 50% | +16.9% | -0.2% | 14% | 2% | 132 / 175 | 13.2 | 24 |
| G8.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm | +31.0% | -25.4% | 2023-02-24 | 1.41 | 755 | 50% | +18.1% | +0.0% | 13% | 1% | 114 / 158 | 18.2 | 24 |
| G8.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm [executed one close later] | +29.8% | -27.3% | 2009-11-03 | 1.35 | 755 | 50% | +17.6% | +0.0% | 13% | 1% | 114 / 158 | 18.2 | 24 |
| G8.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +37.4% | -29.7% | 2023-10-26 | 1.45 | 755 | 50% | +18.1% | +0.0% | 13% | 1% | 114 / 158 | 18.2 | 24 |
| G8.U100.G67 | daily, 5-day confirmation | Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book [executed one close later] | +35.4% | -31.3% | 2023-10-26 | 1.38 | 755 | 50% | +17.6% | +0.0% | 13% | 1% | 114 / 158 | 18.2 | 24 |
| G8.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +27.9% | -28.9% | 2023-03-13 | 1.26 | 601 | 48% | +16.6% | -1.3% | 14% | 2% | 131 / 178 | 16.1 | 24 |
| G8.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +27.5% | -27.8% | 2023-03-13 | 1.30 | 601 | 48% | +16.6% | -1.3% | 14% | 2% | 131 / 178 | 16.1 | 24 |
| G8.U100.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +25.7% | -29.5% | 2023-03-13 | 1.24 | 611 | 45% | +13.2% | -2.4% | 12% | 1% | 119 / 161 | 14.8 | 24 |
| G8.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +24.3% | -32.1% | 2023-03-13 | 1.05 | 459 | 47% | +13.5% | -1.5% | 11% | 1% | 124 / 161 | 11.3 | 24 |
| G8.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.4% | -31.7% | 2023-03-13 | 1.08 | 459 | 47% | +13.5% | -1.5% | 11% | 1% | 124 / 161 | 11.3 | 24 |
| G8.U100.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +23.1% | -30.8% | 2023-03-13 | 1.03 | 430 | 47% | +11.9% | -1.8% | 11% | 1% | 120 / 158 | 10.5 | 24 |
| G8.U100.G67 | month-end | Caution/Exit | drift | storm | +28.8% | -28.8% | 2023-03-13 | 1.27 | 528 | 47% | +19.4% | -1.0% | 14% | 2% | 151 / 194 | 15.5 | 24 |
| G8.U100.G67 | month-end | Caution/Exit | monthly EW | storm | +28.0% | -27.2% | 2023-03-13 | 1.29 | 528 | 47% | +19.4% | -1.0% | 14% | 2% | 151 / 194 | 15.5 | 24 |
| G8.U100.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +27.4% | -31.5% | 2023-03-13 | 1.25 | 542 | 46% | +16.5% | -1.2% | 13% | 1% | 122 / 174 | 14.3 | 24 |
| G8.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +24.5% | -27.9% | 2018-12-24 | 1.27 | 528 | 47% | +19.4% | -1.0% | 14% | 2% | 151 / 194 | 15.5 | 24 |
| G8.U100.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +20.6% | -33.7% | 2019-02-13 | 1.14 | 528 | 47% | +19.4% | -1.0% | 14% | 2% | 151 / 194 | 15.5 | 24 |
| G8.U100.G67 | month-end | Caution/Exit | monthly EW | trend half | +23.3% | -36.2% | 2022-06-14 | 1.16 | 528 | 47% | +19.4% | -1.0% | 14% | 2% | 151 / 194 | 15.5 | 24 |
| G8.U100.G67 | month-end | Caution/Exit | monthly EW | none | +25.3% | -53.3% | 2008-10-27 | 1.05 | 528 | 47% | +19.4% | -1.0% | 14% | 2% | 151 / 194 | 15.5 | 24 |
| S&P 500 | | | | | +8.7% | -53.9% | 2009-03-09 | 0.52 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | G15.U100.G67 | G10.Q75.G67 | G10.U100.G67 | G9.Q75.G67 | G9.U100.G67 | G8.Q75.G67 | G8.U100.G67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -38.5% |
| 2009 | +28.5% | +32.9% | +23.1% | +18.5% | +24.0% | +19.1% | +18.1% | +7.0% | +23.5% |
| 2010 | +28.5% | +46.5% | +32.0% | +56.0% | +30.5% | +56.9% | +28.7% | +58.5% | +12.8% |
| 2011 | -4.3% | +2.2% | -3.7% | +0.0% | -2.2% | +1.6% | -5.2% | +3.1% | -0.0% |
| 2012 | +23.2% | +14.3% | +20.6% | +15.7% | +23.6% | +15.7% | +22.6% | +17.5% | +13.4% |
| 2013 | +43.0% | +51.3% | +52.3% | +50.4% | +54.4% | +50.3% | +52.1% | +50.6% | +29.6% |
| 2014 | +13.6% | +20.7% | +14.1% | +21.8% | +14.5% | +25.1% | +19.7% | +26.9% | +11.4% |
| 2015 | +24.6% | +18.7% | +27.1% | +25.8% | +26.5% | +25.9% | +21.9% | +24.2% | -0.7% |
| 2016 | +7.2% | +10.9% | +4.6% | +5.1% | +2.9% | +7.3% | +6.4% | +10.0% | +9.5% |
| 2017 | +66.5% | +60.1% | +76.1% | +71.8% | +77.7% | +74.2% | +80.8% | +78.1% | +19.4% |
| 2018 | +4.9% | +17.5% | +10.9% | +23.0% | +10.7% | +23.5% | +7.8% | +20.2% | -6.2% |
| 2019 | +50.5% | +45.7% | +46.1% | +53.4% | +40.2% | +44.0% | +41.7% | +52.6% | +28.9% |
| 2020 | +60.5% | +71.8% | +82.8% | +92.5% | +96.5% | +105.7% | +100.5% | +115.9% | +16.3% |
| 2021 | +32.9% | +37.5% | +35.5% | +46.3% | +38.9% | +49.5% | +38.5% | +38.4% | +26.9% |
| 2022 | -16.5% | -15.5% | -17.1% | -16.5% | -17.1% | -16.4% | -16.4% | -16.9% | -19.4% |
| 2023 | +24.7% | +29.2% | +29.8% | +33.4% | +28.7% | +30.8% | +27.5% | +30.3% | +24.2% |
| 2024 | +39.0% | +43.3% | +36.6% | +40.3% | +36.0% | +44.3% | +38.6% | +43.7% | +23.3% |
| 2025 | +28.5% | +27.1% | +22.9% | +27.9% | +27.0% | +29.9% | +27.3% | +30.6% | +16.4% |
| 2026 | +5.0% | +11.7% | +6.7% | +8.2% | +2.6% | +4.3% | +3.4% | +4.4% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | G15.U100.G67 | G10.Q75.G67 | G10.U100.G67 | G9.Q75.G67 | G9.U100.G67 | G8.Q75.G67 | G8.U100.G67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -4.8% | -6.5% | -5.0% | -7.0% | -4.6% | -7.0% | -4.0% | -5.6% | -38.5% |
| 2009 | +25.5% | +23.7% | +26.4% | +21.7% | +27.0% | +23.7% | +25.5% | +23.7% | +23.5% |
| 2010 | +33.3% | +47.2% | +34.7% | +51.2% | +37.1% | +53.9% | +35.9% | +53.9% | +12.8% |
| 2011 | -3.5% | +4.7% | -2.0% | +6.9% | +3.3% | +11.8% | +5.5% | +11.9% | -0.0% |
| 2012 | +22.8% | +21.0% | +23.6% | +17.9% | +25.6% | +17.8% | +24.4% | +18.4% | +13.4% |
| 2013 | +46.1% | +60.2% | +50.3% | +55.7% | +53.7% | +53.5% | +56.1% | +55.1% | +29.6% |
| 2014 | +16.8% | +23.5% | +13.2% | +17.2% | +13.3% | +17.8% | +15.8% | +17.5% | +11.4% |
| 2015 | +23.7% | +17.7% | +25.6% | +20.2% | +25.9% | +22.7% | +22.0% | +21.1% | -0.7% |
| 2016 | +4.1% | +6.8% | +6.5% | +12.0% | +6.4% | +13.6% | +6.5% | +16.7% | +9.5% |
| 2017 | +56.7% | +53.0% | +69.1% | +64.1% | +69.4% | +66.5% | +73.9% | +72.0% | +19.4% |
| 2018 | +4.2% | +13.5% | +13.6% | +21.5% | +10.9% | +21.5% | +11.2% | +23.4% | -6.2% |
| 2019 | +58.0% | +43.7% | +55.1% | +57.3% | +53.2% | +53.3% | +58.8% | +53.3% | +28.9% |
| 2020 | +73.4% | +71.2% | +75.9% | +81.1% | +83.6% | +81.6% | +95.6% | +96.1% | +16.3% |
| 2021 | +29.9% | +32.9% | +31.2% | +37.5% | +33.1% | +39.1% | +35.0% | +39.6% | +26.9% |
| 2022 | -16.5% | -15.3% | -18.2% | -17.3% | -18.3% | -17.0% | -18.2% | -16.8% | -19.4% |
| 2023 | +23.2% | +25.7% | +25.9% | +33.7% | +26.7% | +34.4% | +25.4% | +34.2% | +24.2% |
| 2024 | +46.2% | +45.4% | +48.0% | +45.1% | +44.5% | +46.3% | +42.9% | +44.4% | +23.3% |
| 2025 | +29.5% | +28.9% | +26.0% | +29.0% | +27.6% | +25.5% | +24.7% | +26.8% | +16.4% |
| 2026 | +7.6% | +13.2% | +6.2% | +2.9% | -0.3% | -3.1% | -0.2% | -2.1% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | G15.U100.G67 | G10.Q75.G67 | G10.U100.G67 | G9.Q75.G67 | G9.U100.G67 | G8.Q75.G67 | G8.U100.G67 | S&P 500 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | +0.0% | -0.7% |
| 2008 | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -4.4% | -38.5% |
| 2009 | +28.5% | +33.2% | +23.0% | +18.7% | +23.8% | +19.3% | +17.7% | +6.8% | +23.5% |
| 2010 | +28.4% | +46.3% | +32.2% | +55.7% | +30.8% | +56.1% | +28.7% | +58.4% | +12.8% |
| 2011 | -4.8% | +1.4% | -3.6% | -0.6% | -2.3% | +0.8% | -4.8% | +2.2% | -0.0% |
| 2012 | +23.0% | +13.7% | +20.6% | +14.9% | +23.6% | +15.0% | +22.4% | +17.0% | +13.4% |
| 2013 | +44.9% | +51.4% | +56.7% | +50.7% | +59.0% | +50.7% | +56.9% | +51.0% | +29.6% |
| 2014 | +17.8% | +25.6% | +19.8% | +28.9% | +20.5% | +33.2% | +26.7% | +35.8% | +11.4% |
| 2015 | +25.8% | +19.7% | +28.5% | +26.9% | +28.6% | +27.3% | +24.9% | +26.1% | -0.7% |
| 2016 | +5.7% | +8.8% | +3.7% | +3.0% | +0.8% | +5.0% | +3.2% | +7.3% | +9.5% |
| 2017 | +68.2% | +62.1% | +78.5% | +73.0% | +80.3% | +74.8% | +82.4% | +78.6% | +19.4% |
| 2018 | +4.5% | +17.5% | +10.9% | +23.7% | +10.9% | +24.2% | +7.4% | +19.5% | -6.2% |
| 2019 | +49.4% | +45.9% | +43.4% | +50.1% | +38.5% | +41.8% | +39.9% | +50.1% | +28.9% |
| 2020 | +64.4% | +75.6% | +87.2% | +97.9% | +101.3% | +111.5% | +106.2% | +122.4% | +16.3% |
| 2021 | +33.4% | +37.5% | +34.7% | +45.1% | +37.7% | +48.0% | +36.1% | +36.8% | +26.9% |
| 2022 | -16.7% | -15.8% | -17.3% | -16.7% | -17.4% | -16.6% | -16.7% | -17.3% | -19.4% |
| 2023 | +23.2% | +28.4% | +29.0% | +33.8% | +28.1% | +30.2% | +27.2% | +30.1% | +24.2% |
| 2024 | +41.0% | +43.3% | +36.5% | +39.0% | +35.9% | +44.2% | +38.5% | +42.8% | +23.3% |
| 2025 | +26.7% | +26.2% | +20.3% | +25.8% | +24.0% | +27.2% | +24.1% | +27.7% | +16.4% |
| 2026 | +3.8% | +9.8% | +5.9% | +7.2% | +2.4% | +3.1% | +2.9% | +3.5% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +20.3% | +62.2% | +102.8% | +20.8% | +61.1% |  | +53.4% |
| G15.Q75.G67 | daily | monthly EW | storm | +20.1% | +63.1% | +100.4% | +21.9% | +59.7% |  | +53.0% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +22.6% | +58.8% | +111.3% | +23.8% | +53.4% |  | +54.0% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +22.3% | +60.6% | +108.2% | +24.3% | +53.0% |  | +53.7% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +24.3% | +60.9% | +104.1% | +24.2% | +53.2% |  | +53.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +24.1% | +62.0% | +100.1% | +25.7% | +53.1% |  | +53.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +17.9% | +59.5% | +98.0% | +26.1% | +52.3% |  | +50.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +24.8% | +66.1% | +95.1% | +26.5% | +49.8% |  | +52.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +24.8% | +65.3% | +99.3% | +26.5% | +49.5% |  | +53.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +22.7% | +59.6% | +103.9% | +23.7% | +43.5% |  | +50.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +23.5% | +62.4% | +108.4% | +26.4% | +50.9% |  | +54.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +23.1% | +65.4% | +115.1% | +23.9% | +54.8% |  | +56.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +23.1% | +63.7% | +110.4% | +23.5% | +53.0% |  | +54.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +23.6% | +65.8% | +113.4% | +24.9% | +51.9% |  | +55.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +22.9% | +42.9% | +79.1% | +22.7% | +38.0% |  | +41.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +21.7% | +25.6% | +59.9% | +19.6% | +24.0% |  | +30.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +25.0% | +47.4% | +90.3% | +27.5% | +42.3% |  | +46.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +27.9% | +72.0% | +125.2% | +37.3% | +62.7% |  | +65.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +21.8% | +32.6% | +64.3% | +20.7% | +30.8% |  | +34.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +23.7% | +38.2% | +78.6% | +27.9% | +29.1% |  | +39.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +24.9% | +32.6% | +61.5% | +22.2% | +30.8% |  | +34.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +24.1% | +37.4% | +73.3% | +18.3% | +36.0% |  | +37.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +51.8% | +103.1% | +154.7% | +26.4% | +84.3% |  | +84.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +32.2% | +76.1% | +115.4% | +23.2% | +61.9% |  | +61.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +27.9% | +76.1% | +114.9% | +23.9% | +54.4% |  | +59.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +24.1% | +61.8% | +90.1% | +25.7% | +51.8% |  | +50.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +24.1% | +66.0% | +103.6% | +25.7% | +57.2% |  | +55.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +24.1% | +88.2% | +133.4% | +25.7% | +74.8% |  | +69.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +24.1% | +70.1% | +117.1% | +25.7% | +62.9% |  | +60.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +24.1% | +92.7% | +148.3% | +25.7% | +80.9% |  | +74.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +24.1% | +91.9% | +150.6% | +25.7% | +80.7% |  | +74.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +24.1% | +69.8% | +117.2% | +25.7% | +53.7% |  | +58.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +24.1% | +95.4% | +143.6% | +25.7% | +69.2% |  | +71.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +24.1% | +98.0% | +160.3% | +25.7% | +71.6% |  | +76.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +24.1% | +99.1% | +161.7% | +25.7% | +74.7% |  | +77.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +40.2% | +62.0% | +100.1% | +24.4% | +53.1% |  | +56.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +40.2% | +103.1% | +154.7% | +24.4% | +84.3% |  | +81.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +24.1% | +103.1% | +154.7% | +25.7% | +84.3% |  | +78.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +51.8% | +62.0% | +100.1% | +26.4% | +53.1% |  | +58.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +51.8% | +62.0% | +100.1% | +51.9% | +53.1% |  | +63.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +21.8% | +62.0% | +100.1% | +20.6% | +53.1% |  | +51.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +51.8% | +62.0% | +100.1% | +26.4% | +53.1% |  | +58.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +51.8% | +62.0% | +100.1% | +50.0% | +53.1% |  | +63.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +47.8% | +62.0% | +100.1% | +28.1% | +53.1% |  | +58.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +47.8% | +103.1% | +154.7% | +28.1% | +84.3% |  | +83.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +47.8% | +103.1% | +154.7% | +53.9% | +84.3% |  | +88.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +22.0% | +103.1% | +154.7% | +25.0% | +84.3% |  | +77.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +47.8% | +103.1% | +154.7% | +28.1% | +84.3% |  | +83.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +47.8% | +103.1% | +154.7% | +52.0% | +84.3% |  | +88.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | +44.2% | +64.2% | +117.1% | +50.8% | +83.9% |  | +72.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | +46.5% | +73.9% | +137.9% | +52.0% | +84.3% |  | +78.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | +47.8% | +84.0% | +149.4% | +52.0% | +84.3% |  | +83.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | +48.6% | +92.1% | +153.9% | +52.0% | +84.3% |  | +86.2% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +27.7% | +57.6% | +103.8% | +22.3% | +64.9% |  | +55.3% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +27.7% | +58.3% | +100.0% | +24.3% | +62.4% |  | +54.5% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +31.6% | +68.1% | +124.8% | +35.5% | +72.9% |  | +66.6% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +57.1% | +96.1% | +153.2% | +44.4% | +94.7% |  | +89.1% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +25.4% | +55.6% | +115.0% | +14.7% | +62.3% |  | +54.6% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +25.1% | +56.2% | +113.5% | +15.0% | +57.9% |  | +53.5% |
| G15.Q75.G67 | month-end | drift | storm | +21.2% | +66.6% | +120.6% | +22.5% | +62.4% |  | +58.7% |
| G15.Q75.G67 | month-end | monthly EW | storm | +21.2% | +67.2% | +114.8% | +24.1% | +59.1% |  | +57.3% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +20.3% | +45.6% | +86.9% | +20.4% | +42.8% |  | +43.2% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +19.3% | +26.3% | +62.0% | +16.8% | +27.9% |  | +30.5% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +18.7% | +49.2% | +100.3% | +27.4% | +47.6% |  | +48.6% |
| G15.Q75.G67 | month-end | monthly EW | none | +17.7% | +75.4% | +145.7% | +35.8% | +69.7% |  | +68.9% |
| G15.U100.G67 | daily | drift | storm | +13.1% | +59.6% | +108.5% | +23.3% | +61.8% |  | +53.3% |
| G15.U100.G67 | daily | monthly EW | storm | +12.8% | +57.7% | +103.8% | +23.8% | +60.8% |  | +51.8% |
| G15.U100.G67 | daily, 3-day confirmation | drift | storm | +23.2% | +46.7% | +118.8% | +26.4% | +56.1% |  | +54.3% |
| G15.U100.G67 | daily, 3-day confirmation | monthly EW | storm | +22.7% | +47.2% | +116.2% | +25.7% | +55.9% |  | +53.5% |
| G15.U100.G67 | daily, 5-day confirmation | drift | storm | +25.3% | +56.3% | +115.3% | +29.5% | +51.3% |  | +55.5% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | storm | +24.9% | +55.8% | +112.0% | +30.4% | +51.4% |  | +54.9% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +14.4% | +53.6% | +107.2% | +31.0% | +51.0% |  | +51.4% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +23.1% | +37.5% | +84.6% | +25.9% | +38.3% |  | +41.9% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +21.4% | +20.9% | +60.1% | +21.4% | +25.9% |  | +29.9% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | trend half | +28.4% | +41.4% | +94.8% | +30.3% | +42.6% |  | +47.5% |
| G15.U100.G67 | daily, 5-day confirmation | monthly EW | none | +34.6% | +64.3% | +135.2% | +40.3% | +60.8% |  | +67.1% |
| G15.U100.G67 | daily, 5-day confirmation, list join | drift | storm | +29.1% | +52.4% | +113.1% | +26.6% | +61.0% |  | +56.4% |
| G15.U100.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +28.9% | +51.0% | +109.7% | +28.4% | +58.7% |  | +55.3% |
| G15.U100.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +20.3% | +62.4% | +117.0% | +14.5% | +54.2% |  | +53.7% |
| G15.U100.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +20.1% | +59.0% | +113.3% | +14.9% | +51.2% |  | +51.7% |
| G15.U100.G67 | month-end | drift | storm | +16.1% | +54.2% | +114.9% | +25.4% | +61.0% |  | +54.3% |
| G15.U100.G67 | month-end | monthly EW | storm | +15.7% | +52.7% | +107.9% | +26.8% | +57.9% |  | +52.2% |
| G15.U100.G67 | month-end | monthly EW | storm + trend half | +15.7% | +34.1% | +82.4% | +22.3% | +43.4% |  | +39.6% |
| G15.U100.G67 | month-end | monthly EW | storm + trend out | +15.7% | +17.4% | +59.6% | +17.8% | +30.0% |  | +28.1% |
| G15.U100.G67 | month-end | monthly EW | trend half | +15.7% | +37.6% | +94.8% | +28.6% | +48.0% |  | +44.9% |
| G15.U100.G67 | month-end | monthly EW | none | +15.7% | +60.3% | +136.0% | +36.6% | +68.0% |  | +63.3% |
| G10.Q75.G67 | daily | drift | storm | +27.8% | +59.3% | +129.2% | +26.6% | +50.4% |  | +58.7% |
| G10.Q75.G67 | daily | monthly EW | storm | +27.4% | +62.2% | +124.5% | +27.3% | +49.4% |  | +58.1% |
| G10.Q75.G67 | daily, 3-day confirmation | drift | storm | +23.6% | +59.6% | +148.9% | +29.8% | +48.3% |  | +62.0% |
| G10.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +23.1% | +62.6% | +144.6% | +29.2% | +47.6% |  | +61.4% |
| G10.Q75.G67 | daily, 5-day confirmation | drift | storm | +20.6% | +55.2% | +133.9% | +30.1% | +44.2% |  | +56.8% |
| G10.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +20.1% | +58.0% | +129.3% | +30.9% | +44.0% |  | +56.5% |
| G10.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +14.2% | +54.6% | +125.6% | +30.4% | +42.4% |  | +53.4% |
| G10.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +19.2% | +38.0% | +102.9% | +28.2% | +29.0% |  | +43.4% |
| G10.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +18.3% | +20.1% | +78.9% | +25.4% | +15.1% |  | +31.6% |
| G10.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +21.1% | +42.7% | +119.6% | +30.1% | +33.2% |  | +49.3% |
| G10.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +23.5% | +68.5% | +168.1% | +38.6% | +53.3% |  | +70.4% |
| G10.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +26.6% | +58.7% | +133.4% | +27.3% | +50.8% |  | +59.4% |
| G10.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +26.3% | +60.7% | +127.1% | +29.5% | +49.7% |  | +58.7% |
| G10.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +27.0% | +56.3% | +142.2% | +15.4% | +54.3% |  | +59.1% |
| G10.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +26.8% | +59.0% | +140.0% | +15.1% | +54.4% |  | +59.1% |
| G10.Q75.G67 | month-end | drift | storm | +20.8% | +63.3% | +130.9% | +25.5% | +55.0% |  | +59.1% |
| G10.Q75.G67 | month-end | monthly EW | storm | +20.8% | +65.2% | +120.7% | +26.9% | +52.2% |  | +57.2% |
| G10.Q75.G67 | month-end | monthly EW | storm + trend half | +20.8% | +43.3% | +91.5% | +24.4% | +36.5% |  | +43.3% |
| G10.Q75.G67 | month-end | monthly EW | storm + trend out | +20.8% | +23.9% | +65.6% | +21.8% | +22.1% |  | +30.8% |
| G10.Q75.G67 | month-end | monthly EW | trend half | +16.7% | +47.3% | +104.2% | +30.1% | +41.1% |  | +47.9% |
| G10.Q75.G67 | month-end | monthly EW | none | +12.5% | +74.1% | +149.9% | +36.1% | +62.5% |  | +67.0% |
| G10.U100.G67 | daily | drift | storm | +27.2% | +73.9% | +137.9% | +35.0% | +55.1% |  | +65.8% |
| G10.U100.G67 | daily | monthly EW | storm | +27.1% | +74.0% | +133.4% | +34.7% | +53.9% |  | +64.7% |
| G10.U100.G67 | daily, 3-day confirmation | drift | storm | +15.4% | +61.4% | +145.8% | +32.7% | +49.9% |  | +61.0% |
| G10.U100.G67 | daily, 3-day confirmation | monthly EW | storm | +15.0% | +62.3% | +143.5% | +30.8% | +48.5% |  | +60.0% |
| G10.U100.G67 | daily, 5-day confirmation | drift | storm | +10.9% | +60.8% | +138.9% | +35.2% | +47.3% |  | +58.6% |
| G10.U100.G67 | daily, 5-day confirmation | monthly EW | storm | +10.7% | +64.0% | +135.4% | +34.7% | +46.8% |  | +58.3% |
| G10.U100.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | -5.6% | +62.0% | +129.0% | +33.9% | +46.3% |  | +53.1% |
| G10.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +10.7% | +44.5% | +104.6% | +31.2% | +32.9% |  | +44.8% |
| G10.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +10.7% | +26.8% | +77.1% | +27.6% | +20.0% |  | +32.4% |
| G10.U100.G67 | daily, 5-day confirmation | monthly EW | trend half | +11.5% | +48.7% | +115.9% | +32.9% | +37.4% |  | +49.3% |
| G10.U100.G67 | daily, 5-day confirmation | monthly EW | none | +11.2% | +73.3% | +161.1% | +40.4% | +56.6% |  | +68.5% |
| G10.U100.G67 | daily, 5-day confirmation, list join | drift | storm | +15.9% | +69.4% | +129.5% | +37.4% | +52.5% |  | +61.0% |
| G10.U100.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +15.8% | +70.2% | +125.2% | +38.4% | +50.8% |  | +60.1% |
| G10.U100.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +0.5% | +73.7% | +144.6% | +16.1% | +51.9% |  | +57.4% |
| G10.U100.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +0.2% | +73.7% | +142.4% | +16.0% | +50.3% |  | +56.5% |
| G10.U100.G67 | month-end | drift | storm | +13.1% | +67.9% | +130.7% | +33.5% | +53.3% |  | +59.7% |
| G10.U100.G67 | month-end | monthly EW | storm | +12.9% | +67.5% | +120.2% | +35.0% | +49.6% |  | +57.0% |
| G10.U100.G67 | month-end | monthly EW | storm + trend half | +12.9% | +47.3% | +92.5% | +31.2% | +36.0% |  | +44.0% |
| G10.U100.G67 | month-end | monthly EW | storm + trend out | +12.9% | +29.0% | +67.7% | +27.4% | +23.4% |  | +32.1% |
| G10.U100.G67 | month-end | monthly EW | trend half | +12.9% | +51.1% | +105.3% | +36.9% | +40.5% |  | +49.3% |
| G10.U100.G67 | month-end | monthly EW | none | +12.9% | +75.9% | +149.4% | +42.9% | +59.4% |  | +68.1% |
| G9.Q75.G67 | daily | drift | storm | +25.4% | +55.6% | +133.1% | +27.2% | +44.1% |  | +57.1% |
| G9.Q75.G67 | daily | monthly EW | storm | +24.9% | +58.1% | +128.2% | +27.8% | +43.8% |  | +56.6% |
| G9.Q75.G67 | daily, 3-day confirmation | drift | storm | +25.5% | +49.0% | +160.5% | +28.6% | +41.4% |  | +61.0% |
| G9.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +24.9% | +51.1% | +156.4% | +27.8% | +40.9% |  | +60.2% |
| G9.Q75.G67 | daily, 5-day confirmation | drift | storm | +21.6% | +49.6% | +148.0% | +29.2% | +41.7% |  | +58.0% |
| G9.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +21.2% | +51.5% | +143.4% | +29.9% | +41.5% |  | +57.5% |
| G9.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +2.2% | +49.1% | +137.2% | +31.1% | +40.8% |  | +52.1% |
| G9.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +20.2% | +32.3% | +110.4% | +27.7% | +27.6% |  | +43.7% |
| G9.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +19.3% | +15.2% | +81.3% | +25.5% | +14.7% |  | +31.2% |
| G9.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +21.1% | +36.9% | +127.3% | +34.1% | +31.6% |  | +50.2% |
| G9.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +21.7% | +61.5% | +182.9% | +40.5% | +50.2% |  | +71.4% |
| G9.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +28.1% | +52.4% | +141.5% | +27.5% | +49.3% |  | +59.8% |
| G9.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +27.8% | +53.7% | +135.4% | +29.5% | +48.0% |  | +58.9% |
| G9.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +25.4% | +47.5% | +139.6% | +13.1% | +44.5% |  | +54.0% |
| G9.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +25.1% | +49.7% | +137.0% | +12.8% | +45.3% |  | +54.0% |
| G9.Q75.G67 | month-end | drift | storm | +21.6% | +61.4% | +138.3% | +26.3% | +50.9% |  | +59.7% |
| G9.Q75.G67 | month-end | monthly EW | storm | +21.5% | +63.3% | +127.4% | +27.8% | +48.5% |  | +57.7% |
| G9.Q75.G67 | month-end | monthly EW | storm + trend half | +21.5% | +41.8% | +95.3% | +25.2% | +33.4% |  | +43.4% |
| G9.Q75.G67 | month-end | monthly EW | storm + trend out | +21.5% | +22.7% | +67.0% | +22.7% | +19.6% |  | +30.7% |
| G9.Q75.G67 | month-end | monthly EW | trend half | +21.5% | +45.8% | +106.7% | +32.3% | +37.9% |  | +48.8% |
| G9.Q75.G67 | month-end | monthly EW | none | +21.5% | +72.2% | +154.1% | +39.0% | +58.5% |  | +69.0% |
| G9.U100.G67 | daily | drift | storm | +32.9% | +64.9% | +144.4% | +33.7% | +47.9% |  | +64.7% |
| G9.U100.G67 | daily | monthly EW | storm | +33.1% | +64.8% | +139.5% | +34.7% | +48.5% |  | +64.1% |
| G9.U100.G67 | daily, 3-day confirmation | drift | storm | +16.1% | +48.8% | +166.7% | +27.6% | +43.6% |  | +60.6% |
| G9.U100.G67 | daily, 3-day confirmation | monthly EW | storm | +15.7% | +47.7% | +164.3% | +26.8% | +43.8% |  | +59.7% |
| G9.U100.G67 | daily, 5-day confirmation | drift | storm | +12.9% | +51.9% | +155.4% | +31.3% | +42.1% |  | +58.7% |
| G9.U100.G67 | daily, 5-day confirmation | monthly EW | storm | +12.8% | +54.0% | +151.6% | +31.8% | +42.5% |  | +58.5% |
| G9.U100.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | -3.9% | +54.4% | +144.3% | +32.4% | +42.5% |  | +53.9% |
| G9.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +12.8% | +35.7% | +115.0% | +28.1% | +29.1% |  | +44.1% |
| G9.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +12.8% | +19.1% | +83.0% | +24.3% | +16.6% |  | +31.1% |
| G9.U100.G67 | daily, 5-day confirmation | monthly EW | trend half | +13.6% | +39.6% | +125.9% | +29.5% | +33.2% |  | +48.4% |
| G9.U100.G67 | daily, 5-day confirmation | monthly EW | none | +13.3% | +62.7% | +176.7% | +37.2% | +51.6% |  | +68.3% |
| G9.U100.G67 | daily, 5-day confirmation, list join | drift | storm | +19.7% | +55.6% | +136.0% | +35.3% | +50.5% |  | +59.4% |
| G9.U100.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +19.5% | +57.0% | +131.2% | +37.4% | +49.2% |  | +58.8% |
| G9.U100.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +8.2% | +67.3% | +149.6% | +17.1% | +45.0% |  | +57.5% |
| G9.U100.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +8.4% | +66.3% | +147.3% | +17.5% | +45.4% |  | +57.0% |
| G9.U100.G67 | month-end | drift | storm | +15.4% | +62.9% | +134.0% | +33.7% | +47.5% |  | +58.7% |
| G9.U100.G67 | month-end | monthly EW | storm | +15.2% | +63.4% | +122.8% | +35.7% | +45.0% |  | +56.4% |
| G9.U100.G67 | month-end | monthly EW | storm + trend half | +15.2% | +43.6% | +94.2% | +32.0% | +31.5% |  | +43.3% |
| G9.U100.G67 | month-end | monthly EW | storm + trend out | +15.2% | +25.7% | +68.7% | +28.2% | +18.9% |  | +31.3% |
| G9.U100.G67 | month-end | monthly EW | trend half | +15.2% | +47.3% | +106.4% | +39.8% | +35.9% |  | +48.9% |
| G9.U100.G67 | month-end | monthly EW | none | +15.2% | +71.5% | +150.5% | +46.9% | +54.9% |  | +67.8% |
| G8.Q75.G67 | daily | drift | storm | +21.6% | +57.4% | +146.0% | +27.1% | +44.4% |  | +59.3% |
| G8.Q75.G67 | daily | monthly EW | storm | +21.6% | +60.1% | +140.7% | +27.8% | +44.1% |  | +58.9% |
| G8.Q75.G67 | daily, 3-day confirmation | drift | storm | +16.6% | +48.4% | +163.1% | +28.5% | +42.9% |  | +59.9% |
| G8.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +16.8% | +50.7% | +158.3% | +27.5% | +42.3% |  | +59.1% |
| G8.Q75.G67 | daily, 5-day confirmation | drift | storm | +14.1% | +51.0% | +153.8% | +28.3% | +41.3% |  | +57.7% |
| G8.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +14.4% | +53.0% | +148.1% | +28.6% | +41.1% |  | +57.0% |
| G8.Q75.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | +15.3% | +50.7% | +140.5% | +29.8% | +40.3% |  | +55.3% |
| G8.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +13.0% | +33.0% | +115.0% | +26.6% | +27.2% |  | +43.0% |
| G8.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +11.6% | +15.2% | +85.7% | +24.6% | +14.3% |  | +30.3% |
| G8.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +13.0% | +37.5% | +132.2% | +34.7% | +31.1% |  | +49.7% |
| G8.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +14.4% | +63.2% | +188.4% | +41.9% | +49.8% |  | +71.5% |
| G8.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +23.8% | +55.4% | +153.1% | +26.4% | +48.8% |  | +61.5% |
| G8.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +23.9% | +56.6% | +146.3% | +28.1% | +47.6% |  | +60.5% |
| G8.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +20.8% | +47.4% | +151.9% | +12.9% | +48.5% |  | +56.3% |
| G8.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +21.1% | +49.9% | +149.4% | +12.6% | +49.4% |  | +56.5% |
| G8.Q75.G67 | month-end | drift | storm | +19.8% | +67.1% | +152.7% | +25.0% | +50.9% |  | +63.1% |
| G8.Q75.G67 | month-end | monthly EW | storm | +19.6% | +69.5% | +141.6% | +26.5% | +48.0% |  | +61.0% |
| G8.Q75.G67 | month-end | monthly EW | storm + trend half | +19.3% | +46.2% | +104.8% | +24.3% | +32.7% |  | +45.5% |
| G8.Q75.G67 | month-end | monthly EW | storm + trend out | +19.1% | +25.6% | +73.0% | +22.0% | +18.7% |  | +31.7% |
| G8.Q75.G67 | month-end | monthly EW | trend half | +19.3% | +50.2% | +117.2% | +32.8% | +37.4% |  | +51.4% |
| G8.Q75.G67 | month-end | monthly EW | none | +19.6% | +78.7% | +170.8% | +39.4% | +58.4% |  | +73.4% |
| G8.U100.G67 | daily | drift | storm | +37.4% | +57.6% | +158.3% | +33.6% | +47.2% |  | +66.8% |
| G8.U100.G67 | daily | monthly EW | storm | +37.3% | +58.1% | +153.1% | +34.7% | +47.5% |  | +66.2% |
| G8.U100.G67 | daily, 3-day confirmation | drift | storm | +3.4% | +40.7% | +173.0% | +28.4% | +43.0% |  | +57.7% |
| G8.U100.G67 | daily, 3-day confirmation | monthly EW | storm | +3.2% | +40.7% | +169.9% | +27.4% | +43.2% |  | +56.9% |
| G8.U100.G67 | daily, 5-day confirmation | drift | storm | +1.1% | +60.7% | +165.1% | +31.1% | +41.5% |  | +59.9% |
| G8.U100.G67 | daily, 5-day confirmation | monthly EW | storm | +1.4% | +63.2% | +160.1% | +31.4% | +42.1% |  | +59.7% |
| G8.U100.G67 | daily, 5-day confirmation | monthly EW | storm [executed one close later] | -13.6% | +63.0% | +146.8% | +33.0% | +42.4% |  | +54.3% |
| G8.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +1.4% | +43.7% | +119.2% | +28.0% | +28.7% |  | +44.2% |
| G8.U100.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +1.4% | +26.0% | +83.8% | +24.6% | +16.2% |  | +30.4% |
| G8.U100.G67 | daily, 5-day confirmation | monthly EW | trend half | +2.2% | +47.9% | +128.9% | +36.1% | +32.8% |  | +49.6% |
| G8.U100.G67 | daily, 5-day confirmation | monthly EW | none | +1.9% | +72.4% | +182.5% | +44.9% | +51.2% |  | +70.6% |
| G8.U100.G67 | daily, 5-day confirmation, list join | drift | storm | +17.2% | +61.1% | +145.9% | +34.6% | +49.2% |  | +61.6% |
| G8.U100.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +16.9% | +62.5% | +140.8% | +36.7% | +47.9% |  | +61.0% |
| G8.U100.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +6.0% | +57.5% | +162.8% | +17.8% | +42.7% |  | +57.4% |
| G8.U100.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +6.0% | +57.8% | +160.6% | +18.1% | +43.1% |  | +57.1% |
| G8.U100.G67 | month-end | drift | storm | +15.5% | +62.9% | +151.0% | +33.5% | +47.0% |  | +62.0% |
| G8.U100.G67 | month-end | monthly EW | storm | +15.2% | +63.4% | +139.5% | +35.6% | +44.0% |  | +59.5% |
| G8.U100.G67 | month-end | monthly EW | storm + trend half | +15.2% | +43.6% | +104.4% | +31.9% | +30.8% |  | +45.2% |
| G8.U100.G67 | month-end | monthly EW | storm + trend out | +15.2% | +25.7% | +73.8% | +28.3% | +18.5% |  | +32.3% |
| G8.U100.G67 | month-end | monthly EW | trend half | +15.2% | +47.3% | +115.6% | +39.8% | +35.2% |  | +50.6% |
| G8.U100.G67 | month-end | monthly EW | none | +15.2% | +71.5% | +165.2% | +46.9% | +53.7% |  | +70.5% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2007-10-31 → 2008-11-20 (-54%) | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -4.4% | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm [executed one close later] | -7.2% | -27.0% | -21.6% | -24.9% | -25.0% | -20.4% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -4.4% | -27.7% | -22.0% | -21.7% | -21.8% | -20.8% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -4.4% | -28.0% | -21.9% | -21.7% | -21.5% | -20.8% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -4.4% | -24.6% | -22.8% | -22.8% | -22.9% | -20.8% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -4.4% | -25.7% | -22.5% | -24.6% | -23.4% | -23.2% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -4.4% | -28.1% | -22.7% | -24.7% | -23.5% | -26.7% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -4.4% | -29.2% | -22.7% | -25.6% | -23.3% | -22.9% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -4.4% | -27.6% | -22.7% | -25.6% | -23.9% | -22.9% |
| G15.Q75.G67 | storm + trend half | -2.2% | -27.3% | -17.4% | -23.9% | -19.5% | -19.2% |
| G15.Q75.G67 | storm + trend out | 0.0% | -28.6% | -12.3% | -23.9% | -15.9% | -17.4% |
| G15.Q75.G67 | trend half | -27.0% | -29.2% | -23.3% | -31.5% | -20.2% | -19.2% |
| G15.Q75.G67 | none | -47.7% | -30.6% | -33.5% | -37.5% | -24.5% | -21.3% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -4.4% | -20.5% | -13.9% | -22.8% | -16.1% | -15.0% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -4.4% | -21.8% | -16.5% | -23.9% | -18.5% | -19.1% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -11.1% | -20.5% | -13.9% | -29.1% | -16.1% | -15.0% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -4.4% | -20.9% | -19.8% | -18.7% | -18.5% | -19.1% |
| G15.Q75.G67 | storm, V-shape 2x all | -4.4% | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -4.4% | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -4.4% | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm + V 1x all | -4.4% | -26.7% | -22.1% | -23.5% | -23.1% | -21.3% |
| G15.Q75.G67 | storm + V 2x top-quartile | -4.4% | -26.7% | -22.1% | -23.5% | -23.1% | -21.3% |
| G15.Q75.G67 | storm + V 2x all | -4.4% | -26.7% | -22.1% | -23.5% | -23.1% | -21.3% |
| G15.Q75.G67 | storm + V 3x top-quartile | -4.4% | -26.7% | -22.1% | -23.5% | -23.1% | -21.3% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -4.4% | -26.7% | -22.1% | -23.5% | -23.1% | -21.3% |
| G15.Q75.G67 | storm + V stop-sized all | -4.4% | -26.7% | -22.1% | -23.5% | -23.1% | -21.3% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -4.4% | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm + V 2x all, index exit | -4.4% | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -4.4% | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -4.4% | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -4.4% | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -4.4% | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm, 2x in V windows | -4.4% | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -4.4% | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -4.4% | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -4.4% | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -4.4% | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -4.4% | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -4.4% | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -4.4% | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -4.4% | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -4.4% | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -4.4% | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -4.4% | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 10% of the book | -4.4% | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 15% of the book | -4.4% | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 20% of the book | -4.4% | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed; no levered name above 25% of the book | -4.4% | -26.7% | -22.3% | -23.9% | -23.1% | -21.3% |
| G15.U100.G67 | storm | -4.4% | -22.5% | -22.4% | -22.1% | -21.6% | -20.9% |
| G15.U100.G67 | storm [executed one close later] | -7.2% | -23.1% | -21.5% | -23.1% | -23.6% | -20.2% |
| G15.U100.G67 | storm + trend half | -2.2% | -25.2% | -18.4% | -22.1% | -18.4% | -18.7% |
| G15.U100.G67 | storm + trend out | 0.0% | -28.5% | -14.3% | -22.1% | -15.2% | -16.5% |
| G15.U100.G67 | trend half | -26.5% | -26.8% | -23.6% | -28.5% | -19.2% | -18.7% |
| G15.U100.G67 | none | -47.2% | -25.8% | -32.4% | -35.2% | -23.2% | -20.9% |
| G10.Q75.G67 | storm | -4.4% | -26.4% | -23.2% | -25.6% | -23.9% | -23.9% |
| G10.Q75.G67 | storm [executed one close later] | -7.2% | -28.2% | -21.6% | -27.4% | -25.4% | -22.9% |
| G10.Q75.G67 | storm + trend half | -2.2% | -28.1% | -18.3% | -25.6% | -19.8% | -21.7% |
| G10.Q75.G67 | storm + trend out | 0.0% | -30.5% | -13.4% | -25.6% | -15.7% | -19.7% |
| G10.Q75.G67 | trend half | -24.7% | -29.3% | -24.7% | -30.8% | -20.5% | -21.7% |
| G10.Q75.G67 | none | -44.2% | -28.9% | -35.2% | -34.7% | -25.2% | -23.9% |
| G10.U100.G67 | storm | -4.4% | -23.8% | -21.3% | -24.7% | -22.1% | -23.8% |
| G10.U100.G67 | storm [executed one close later] | -7.2% | -24.6% | -19.8% | -26.5% | -23.7% | -23.2% |
| G10.U100.G67 | storm + trend half | -2.2% | -27.3% | -18.2% | -24.7% | -18.4% | -21.6% |
| G10.U100.G67 | storm + trend out | 0.0% | -31.4% | -15.2% | -24.7% | -14.7% | -19.4% |
| G10.U100.G67 | trend half | -24.1% | -28.4% | -22.1% | -29.8% | -19.2% | -21.6% |
| G10.U100.G67 | none | -43.7% | -26.1% | -29.1% | -32.7% | -23.6% | -23.8% |
| G9.Q75.G67 | storm | -4.4% | -26.4% | -22.2% | -25.5% | -23.6% | -25.4% |
| G9.Q75.G67 | storm [executed one close later] | -7.2% | -28.2% | -20.6% | -27.2% | -25.1% | -24.4% |
| G9.Q75.G67 | storm + trend half | -2.2% | -28.1% | -17.6% | -25.5% | -19.6% | -23.1% |
| G9.Q75.G67 | storm + trend out | 0.0% | -30.5% | -12.9% | -25.5% | -15.5% | -21.2% |
| G9.Q75.G67 | trend half | -25.4% | -29.3% | -24.9% | -30.6% | -20.2% | -23.1% |
| G9.Q75.G67 | none | -45.4% | -28.9% | -35.8% | -33.4% | -24.9% | -25.4% |
| G9.U100.G67 | storm | -4.4% | -23.7% | -21.3% | -24.2% | -22.1% | -25.6% |
| G9.U100.G67 | storm [executed one close later] | -7.2% | -24.5% | -19.8% | -26.1% | -23.7% | -24.9% |
| G9.U100.G67 | storm + trend half | -2.2% | -27.2% | -18.2% | -24.2% | -18.5% | -23.1% |
| G9.U100.G67 | storm + trend out | 0.0% | -31.3% | -15.2% | -24.2% | -14.9% | -20.8% |
| G9.U100.G67 | trend half | -23.8% | -28.3% | -22.1% | -29.3% | -19.2% | -23.1% |
| G9.U100.G67 | none | -43.3% | -26.0% | -29.1% | -32.3% | -23.6% | -25.6% |
| G8.Q75.G67 | storm | -4.4% | -25.6% | -22.1% | -25.1% | -23.3% | -26.0% |
| G8.Q75.G67 | storm [executed one close later] | -7.2% | -27.7% | -20.6% | -27.2% | -24.9% | -24.9% |
| G8.Q75.G67 | storm + trend half | -2.2% | -28.1% | -17.4% | -25.1% | -19.4% | -23.4% |
| G8.Q75.G67 | storm + trend out | 0.0% | -31.2% | -12.7% | -25.1% | -15.4% | -21.2% |
| G8.Q75.G67 | trend half | -24.9% | -29.3% | -24.7% | -34.3% | -20.1% | -23.4% |
| G8.Q75.G67 | none | -44.7% | -28.2% | -35.8% | -43.9% | -24.6% | -26.0% |
| G8.U100.G67 | storm | -4.4% | -23.9% | -21.0% | -24.4% | -21.4% | -25.9% |
| G8.U100.G67 | storm [executed one close later] | -7.2% | -24.7% | -19.3% | -25.8% | -23.1% | -25.3% |
| G8.U100.G67 | storm + trend half | -2.2% | -27.0% | -17.7% | -24.4% | -17.8% | -23.4% |
| G8.U100.G67 | storm + trend out | 0.0% | -30.9% | -14.4% | -24.4% | -14.2% | -20.9% |
| G8.U100.G67 | trend half | -24.3% | -28.2% | -22.5% | -33.7% | -18.6% | -23.4% |
| G8.U100.G67 | none | -44.0% | -26.2% | -30.4% | -43.3% | -22.9% | -25.9% |
| exposure: storm (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.11 | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.52 | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.13 | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.16 | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.16 | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -48.8% | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +45.0% | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.9% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 59; median capture 24%, median share of time held 36%, median round trips 5, median re-buy price vs the previous exit +27.0% (100% of re-entries above the exit price), median worst stock drawdown in the span -55% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CSU.TO | 2009-05-08 → 2025-07-23 | 16.2 | 8 | 52% | +14338% | +1401% | 54% | -30% | +1% | +227% | +16% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| TDG | 2008-01-03 → 2024-11-27 | 16.9 | 5 | 23% | +6968% | +83% | 14% | -63% | -10% | +127% | +164% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 5 | 27% | +6125% | +56% | 11% | -48% | -16% | +67% | +35% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 9 | 39% | +5097% | +216% | 29% | -85% | -23% | +191% | +21% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 5 | 15% | +5064% | +74% | 14% | -38% | -11% | +38% | +194% |
| MELI | 2010-04-19 → 2025-08-14 | 15.3 | 16 | 37% | +4761% | -1% | -0% | -69% | -28% | +37% | +23% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 13 | 46% | +4031% | +310% | 38% | -53% | -11% | +82% | +20% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 12 | 35% | +3999% | +21% | 5% | -59% | -27% | +45% | +18% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 10 | 33% | +3268% | +114% | 22% | -64% | -17% | +97% | +19% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 5 | 31% | +2777% | +114% | 23% | -66% | -15% | +120% | +87% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 13 | 31% | +2740% | -29% | -10% | -54% | -18% | +42% | +18% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 8 | 22% | +2436% | +49% | 12% | -66% | -22% | +67% | +22% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 2 | 15% | +2059% | -11% | -4% | -73% | -34% | +34% | +2335% |
| DPLM.L | 2010-11-18 → 2026-11-19 | 16.0 | 16 | 42% | +1904% | -10% | -3% | -48% | -19% | +17% | +16% |
| NFLX | 2011-01-05 → 2021-04-27 | 10.3 | 6 | 34% | +1869% | +163% | 32% | -82% | -19% | +136% | +44% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 48% | +1826% | +69% | 18% | -51% | -19% | +83% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 7% | +1825% | -11% | -4% | -61% | -5% | -0% | +54% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| HEI | 2013-01-30 → 2025-10-31 | 12.8 | 3 | 11% | +1646% | +19% | 6% | -58% | -9% | +23% | +548% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| SIKA.SW | 2009-07-31 → 2023-06-26 | 13.9 | 2 | 16% | +1609% | +99% | 24% | -52% | +2% | +95% | +761% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +232% | 43% | -51% | -14% | +104% | +12% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 33% | +1506% | +90% | 23% | -33% | -7% | +76% | +9% |
| FPH.NZ | 2009-08-05 → 2021-02-05 | 11.5 | 3 | 18% | +1484% | +107% | 26% | -36% | -11% | +117% | +287% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 3 | 27% | +1471% | +241% | 45% | -61% | -5% | +149% | +200% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 49% | +1456% | +179% | 37% | -48% | -23% | +105% | +26% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 54% | +1437% | +1249% | 95% | -64% | -10% | +753% | -0% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 66; median capture 28%, median share of time held 43%, median round trips 8, median re-buy price vs the previous exit +19.5% (100% of re-entries above the exit price), median worst stock drawdown in the span -53% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CSU.TO | 2009-05-08 → 2025-07-23 | 16.2 | 13 | 74% | +14338% | +2410% | 65% | -30% | -19% | +227% | +14% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 7 | 36% | +9097% | +249% | 28% | -64% | -24% | +230% | +45% |
| TDG | 2008-01-03 → 2025-08-21 | 17.6 | 9 | 36% | +7782% | +102% | 16% | -63% | -13% | +127% | +30% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 5 | 27% | +6125% | +56% | 11% | -48% | -16% | +67% | +35% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 9 | 39% | +5097% | +225% | 30% | -85% | -23% | +191% | +21% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 11 | 35% | +5064% | +199% | 28% | -38% | -11% | +43% | +15% |
| MELI | 2010-04-19 → 2025-08-14 | 15.3 | 19 | 43% | +4761% | -2% | -0% | -69% | -28% | +37% | +17% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 16 | 54% | +4031% | +367% | 41% | -53% | -11% | +82% | +18% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 14 | 38% | +3999% | +13% | 3% | -59% | -27% | +45% | +17% |
| BKNG | 2008-05-30 → 2025-10-02 | 17.3 | 15 | 41% | +3990% | +159% | 26% | -66% | -22% | +67% | +19% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 10 | 33% | +3268% | +114% | 22% | -64% | -17% | +97% | +19% |
| PANW | 2014-02-07 → 2026-11-12 | 12.8 | 12 | 47% | +2844% | +98% | 20% | -48% | -23% | +105% | +25% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 6 | 34% | +2777% | +95% | 20% | -66% | -15% | +120% | +36% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 14 | 36% | +2740% | -24% | -8% | -54% | -18% | +42% | +20% |
| MPWR | 2015-11-03 → 2026-07-22 | 10.7 | 9 | 63% | +2341% | +432% | 52% | -52% | -19% | +122% | +21% |
| NFLX | 2011-01-05 → 2022-01-05 | 11.0 | 7 | 34% | +2110% | +134% | 27% | -82% | -19% | +136% | +35% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 2 | 15% | +2059% | -11% | -4% | -73% | -34% | +34% | +2335% |
| DPLM.L | 2010-11-18 → 2026-11-19 | 16.0 | 17 | 51% | +1904% | +34% | 10% | -48% | -19% | +25% | +17% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 48% | +1826% | +69% | 18% | -51% | -19% | +83% | +20% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 7% | +1825% | -11% | -4% | -61% | -5% | -0% | +54% |
| SIKA.SW | 2009-07-31 → 2024-10-21 | 15.2 | 5 | 17% | +1758% | +51% | 14% | -52% | -13% | +95% | +15% |
| HEI | 2013-01-30 → 2026-12-31 | 13.9 | 10 | 46% | +1739% | +253% | 43% | -58% | -14% | +147% | +15% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +232% | 43% | -51% | -14% | +104% | +12% |
| ASML.AS | 2012-02-14 → 2024-07-30 | 12.5 | 7 | 32% | +1577% | +91% | 23% | -56% | -4% | +81% | +36% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 6 | 24% | +1555% | +105% | 25% | -64% | -9% | +55% | +16% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 5 | 36% | +1506% | +70% | 19% | -33% | -11% | +76% | +13% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 75; median capture 41%, median share of time held 49%, median round trips 4, median re-buy price vs the previous exit +44.8% (100% of re-entries above the exit price), median worst stock drawdown in the span -55% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CSU.TO | 2009-05-08 → 2025-10-31 | 16.5 | 4 | 78% | +10608% | +4142% | 80% | -34% | +1% | +2176% | +20% |
| TDG | 2008-01-03 → 2025-11-28 | 17.9 | 6 | 51% | +8125% | +414% | 37% | -63% | -11% | +157% | +75% |
| 2382.HK | 2012-03-02 → 2022-02-28 | 10.0 | 3 | 78% | +7825% | +2298% | 73% | -64% | -17% | +773% | +90% |
| AVGO | 2014-10-20 → 2026-12-31 | 12.2 | 2 | 46% | +6530% | +690% | 49% | -48% | +129% | +245% | +739% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 3 | 79% | +5612% | +1134% | 62% | -82% | -10% | +638% | +162% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 3 | 75% | +5097% | +1310% | 67% | -85% | +45% | +234% | +115% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 5 | 43% | +5064% | +403% | 41% | -38% | +27% | +53% | +81% |
| REGN | 2009-07-29 → 2024-10-09 | 15.2 | 9 | 47% | +4630% | +318% | 37% | -54% | -18% | +610% | +30% |
| MELI | 2010-04-19 → 2025-11-28 | 15.6 | 11 | 71% | +4241% | +397% | 43% | -69% | -13% | +233% | +19% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 64% | +4069% | +1113% | 67% | -52% | -27% | +574% | +100% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 7 | 60% | +4031% | +1253% | 70% | -53% | -7% | +771% | +15% |
| AXON | 2013-08-20 → 2026-05-29 | 12.8 | 8 | 64% | +4028% | +121% | 21% | -60% | -44% | +114% | +34% |
| BKNG | 2008-05-30 → 2025-12-31 | 17.6 | 4 | 45% | +3946% | +952% | 64% | -66% | -22% | +866% | +22% |
| NVDA | 2017-05-16 → 2026-12-31 | 9.6 | 3 | 67% | +3894% | +203% | 30% | -66% | -14% | +210% | +266% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 4 | 64% | +3268% | +964% | 67% | -64% | -17% | +365% | +31% |
| SMCI | 2012-01-19 → 2025-10-29 | 13.8 | 4 | 37% | +3046% | +366% | 45% | -85% | -5% | +158% | +42% |
| NVMI.TA | 2016-05-11 → 2026-10-30 | 10.5 | 3 | 63% | +2671% | +137% | 26% | -52% | -10% | +139% | +243% |
| CPRT | 2009-08-18 → 2025-03-05 | 15.5 | 3 | 39% | +2380% | +386% | 49% | -44% | -5% | +334% | +158% |
| BEAN.SW | 2010-06-03 → 2026-11-30 | 16.5 | 3 | 26% | +2237% | +108% | 23% | -48% | -14% | +66% | +267% |
| RMS.PA | 2009-09-14 → 2025-07-23 | 15.9 | 15 | 65% | +2134% | +176% | 33% | -46% | -13% | +54% | +15% |
| DPLM.L | 2010-11-18 → 2026-12-31 | 16.1 | 13 | 49% | +1991% | +63% | 16% | -48% | -19% | +129% | +17% |
| ODFL | 2012-10-19 → 2023-12-12 | 11.1 | 2 | 36% | +1840% | +157% | 32% | -38% | +23% | +110% | +654% |
| URI | 2012-12-24 → 2025-12-31 | 13.0 | 2 | 44% | +1758% | +185% | 36% | -64% | +34% | +113% | +553% |
| ULTA | 2010-09-10 → 2023-06-30 | 12.8 | 6 | 59% | +1716% | +374% | 54% | -65% | -6% | +231% | +34% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 10 | 67% | +1668% | +478% | 61% | -70% | -9% | +175% | +16% |
| SIKA.SW | 2009-07-31 → 2023-06-26 | 13.9 | 4 | 27% | +1609% | +108% | 26% | -52% | -3% | +82% | +100% |
| PANW | 2014-02-07 → 2025-11-26 | 11.8 | 7 | 76% | +1591% | +387% | 56% | -48% | -23% | +204% | +26% |
| META | 2013-08-15 → 2026-04-30 | 12.7 | 8 | 62% | +1587% | +234% | 43% | -77% | -15% | +153% | +17% |
| FTNT | 2010-11-23 → 2023-11-30 | 13.0 | 10 | 67% | +1572% | +366% | 55% | -51% | -14% | +77% | +10% |
| RHM.DE | 2010-12-23 → 2026-12-31 | 16.0 | 2 | 12% | +1526% | -62% | -35% | -67% | -59% | -8% | +4156% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 68; median capture 38%, median share of time held 50%, median round trips 4, median re-buy price vs the previous exit +38.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -54% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CSU.TO | 2009-05-08 → 2025-10-31 | 16.5 | 4 | 78% | +10608% | +4142% | 80% | -34% | +1% | +2176% | +20% |
| TDG | 2008-01-03 → 2025-11-28 | 17.9 | 5 | 29% | +8125% | +82% | 14% | -63% | -10% | +157% | +166% |
| 2382.HK | 2012-03-02 → 2022-02-28 | 10.0 | 3 | 78% | +7825% | +2298% | 73% | -64% | -17% | +773% | +90% |
| AVGO | 2014-10-20 → 2026-12-31 | 12.2 | 2 | 42% | +6530% | +427% | 40% | -48% | +53% | +245% | +1158% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 3 | 79% | +5612% | +1134% | 62% | -82% | -10% | +638% | +162% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 4 | 70% | +5097% | +973% | 60% | -85% | +19% | +191% | +31% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 5 | 32% | +5064% | +173% | 25% | -38% | -11% | +53% | +91% |
| MELI | 2010-04-19 → 2025-11-28 | 15.6 | 11 | 71% | +4241% | +397% | 43% | -69% | -13% | +233% | +19% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 63% | +4069% | +937% | 63% | -52% | -27% | +406% | +25% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 7 | 60% | +4031% | +1253% | 70% | -53% | -7% | +771% | +15% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 4 | 64% | +3268% | +964% | 67% | -64% | -17% | +365% | +31% |
| BKNG | 2008-05-30 → 2025-03-14 | 16.8 | 4 | 42% | +3256% | +773% | 62% | -66% | -22% | +866% | +22% |
| SMCI | 2012-01-19 → 2025-10-29 | 13.8 | 4 | 37% | +3046% | +366% | 45% | -85% | -5% | +158% | +42% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 9 | 42% | +2740% | +39% | 10% | -54% | -18% | +155% | +30% |
| NVDA | 2017-12-27 → 2026-12-31 | 9.0 | 3 | 59% | +2664% | +43% | 11% | -66% | -35% | +179% | +349% |
| AXON | 2014-01-14 → 2026-05-29 | 12.4 | 9 | 58% | +2383% | -32% | -12% | -60% | -44% | +114% | +51% |
| DPLM.L | 2010-11-18 → 2026-12-31 | 16.1 | 13 | 49% | +1991% | +63% | 16% | -48% | -19% | +129% | +17% |
| BEAN.SW | 2010-08-09 → 2026-11-30 | 16.3 | 3 | 17% | +1833% | +76% | 19% | -48% | -14% | +47% | +261% |
| RMS.PA | 2010-08-13 → 2025-07-23 | 14.9 | 15 | 60% | +1769% | +186% | 36% | -46% | -13% | +54% | +13% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 12 | 60% | +1668% | +404% | 56% | -70% | -9% | +142% | +15% |
| PANW | 2014-02-07 → 2025-05-30 | 11.3 | 9 | 58% | +1656% | +281% | 47% | -48% | -23% | +105% | +24% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 54% | +1626% | +151% | 32% | -77% | -20% | +153% | +17% |
| SIKA.SW | 2009-07-31 → 2023-06-26 | 13.9 | 3 | 21% | +1609% | +130% | 29% | -52% | +2% | +95% | +375% |
| FTNT | 2010-11-23 → 2023-11-30 | 13.0 | 11 | 61% | +1572% | +243% | 44% | -51% | -14% | +77% | +15% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 5 | 22% | +1555% | +41% | 12% | -64% | -9% | +42% | +48% |
| FTAI | 2019-11-05 → 2026-11-30 | 7.1 | 2 | 32% | +1523% | -28% | -12% | -73% | -34% | +9% | +2151% |
| NOW | 2014-01-14 → 2025-10-31 | 11.8 | 6 | 77% | +1495% | +550% | 68% | -51% | -14% | +479% | +14% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 5 | 49% | +1471% | +133% | 31% | -61% | -34% | +149% | +64% |
| TSLA | 2014-02-13 → 2023-02-28 | 9.0 | 3 | 45% | +1446% | -20% | -8% | -74% | -12% | -4% | +521% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 71% | +1437% | +517% | 67% | -64% | -10% | +290% | +55% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 63; median capture 25%, median share of time held 43%, median round trips 6, median re-buy price vs the previous exit +28.4% (100% of re-entries above the exit price), median worst stock drawdown in the span -55% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CSU.TO | 2009-05-08 → 2025-07-23 | 16.2 | 6 | 55% | +14338% | +2196% | 63% | -30% | +1% | +1001% | +13% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 57% | +9097% | +1129% | 55% | -64% | -11% | +382% | +35% |
| TDG | 2008-01-03 → 2024-11-27 | 16.9 | 5 | 23% | +6968% | +83% | 14% | -63% | -10% | +127% | +164% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 3 | 31% | +6125% | +162% | 23% | -48% | -12% | +234% | +853% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 6 | 52% | +5612% | +164% | 24% | -82% | -28% | +130% | +48% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 6 | 56% | +5097% | +2820% | 85% | -85% | -23% | +680% | +18% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 7 | 21% | +5064% | +114% | 19% | -38% | -11% | +38% | +26% |
| MELI | 2010-04-19 → 2025-08-14 | 15.3 | 16 | 43% | +4761% | +31% | 7% | -69% | -27% | +74% | +23% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 9 | 52% | +4031% | +754% | 58% | -53% | -7% | +146% | +20% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 11 | 44% | +3999% | +87% | 17% | -59% | -27% | +45% | +21% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 47% | +3634% | +31% | 7% | -66% | -27% | +125% | +134% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 10 | 37% | +3268% | +98% | 19% | -64% | -17% | +139% | +20% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 11 | 36% | +2740% | +38% | 10% | -54% | -18% | +97% | +15% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 33% | +2436% | +397% | 50% | -66% | -22% | +425% | +22% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 22% | +2059% | -36% | -14% | -73% | -34% | +34% | +1100% |
| DPLM.L | 2010-11-18 → 2026-11-19 | 16.0 | 16 | 43% | +1904% | -14% | -5% | -48% | -19% | +17% | +17% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 13 | 57% | +1826% | +152% | 31% | -51% | -19% | +104% | +20% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| HEI | 2013-01-30 → 2025-10-31 | 12.8 | 3 | 11% | +1646% | +19% | 6% | -58% | -9% | +23% | +548% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| TSLA | 2014-02-13 → 2022-10-31 | 8.7 | 3 | 33% | +1610% | +4% | 1% | -61% | -5% | +13% | +507% |
| SIKA.SW | 2009-07-31 → 2023-06-26 | 13.9 | 2 | 16% | +1609% | +99% | 24% | -52% | +2% | +95% | +761% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 59% | +1578% | +246% | 44% | -51% | -14% | +119% | +15% |
| FPH.NZ | 2009-08-05 → 2021-02-05 | 11.5 | 3 | 18% | +1484% | +107% | 26% | -36% | -11% | +117% | +287% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 4 | 30% | +1471% | +203% | 40% | -61% | -11% | +149% | +83% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 51% | +1456% | +199% | 40% | -48% | -23% | +105% | +26% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 64% | +1437% | +711% | 77% | -64% | -10% | +412% | +23% |
| RMS.PA | 2010-11-08 → 2025-07-23 | 14.7 | 16 | 51% | +1406% | +90% | 24% | -46% | -15% | +45% | +13% |
| XYZ | 2016-12-13 → 2021-11-30 | 5.0 | 3 | 69% | +1381% | +94% | 25% | -62% | -45% | +340% | +255% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 63; median capture 26%, median share of time held 42%, median round trips 6, median re-buy price vs the previous exit +28.9% (100% of re-entries above the exit price), median worst stock drawdown in the span -55% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CSU.TO | 2009-05-08 → 2025-07-23 | 16.2 | 6 | 55% | +14338% | +2196% | 63% | -30% | +1% | +1001% | +13% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 56% | +9097% | +1146% | 56% | -64% | -11% | +389% | +35% |
| TDG | 2008-01-03 → 2024-11-27 | 16.9 | 5 | 23% | +6968% | +83% | 14% | -63% | -10% | +127% | +164% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 3 | 31% | +6125% | +162% | 23% | -48% | -12% | +234% | +853% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 6 | 50% | +5612% | +445% | 42% | -82% | -28% | +173% | +48% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 6 | 56% | +5097% | +2820% | 85% | -85% | -23% | +680% | +18% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 7 | 21% | +5064% | +114% | 19% | -38% | -11% | +38% | +26% |
| MELI | 2010-04-19 → 2025-08-14 | 15.3 | 16 | 43% | +4761% | +31% | 7% | -69% | -27% | +74% | +23% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 49% | +4069% | +293% | 37% | -52% | -27% | +171% | +35% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 9 | 52% | +4031% | +754% | 58% | -53% | -7% | +146% | +20% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 11 | 42% | +3999% | +31% | 7% | -59% | -27% | +45% | +21% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 45% | +3634% | +69% | 15% | -66% | -16% | +125% | +99% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 10 | 37% | +3268% | +98% | 19% | -64% | -17% | +139% | +20% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 24% | +3042% | +687% | 60% | -72% | +31% | +158% | +121% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 11 | 36% | +2740% | +38% | 10% | -54% | -18% | +97% | +15% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 33% | +2436% | +397% | 50% | -66% | -22% | +425% | +22% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| DPLM.L | 2010-11-18 → 2026-11-19 | 16.0 | 16 | 43% | +1904% | -14% | -5% | -48% | -19% | +17% | +17% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 13 | 57% | +1826% | +152% | 31% | -51% | -19% | +104% | +20% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 29% | +1738% | +12% | 4% | -61% | -5% | +13% | +507% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 14 | 53% | +1668% | +194% | 38% | -70% | -18% | +142% | +19% |
| HEI | 2013-01-30 → 2025-10-31 | 12.8 | 3 | 11% | +1646% | +19% | 6% | -58% | -9% | +23% | +548% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| SIKA.SW | 2009-07-31 → 2023-06-26 | 13.9 | 2 | 16% | +1609% | +99% | 24% | -52% | +2% | +95% | +761% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 59% | +1578% | +246% | 44% | -51% | -14% | +119% | +15% |
| FPH.NZ | 2009-08-05 → 2021-02-05 | 11.5 | 3 | 18% | +1484% | +107% | 26% | -36% | -11% | +117% | +287% |
| XPO | 2010-09-23 → 2018-08-01 | 7.9 | 4 | 30% | +1471% | +203% | 40% | -61% | -11% | +149% | +83% |
| PANW | 2014-02-07 → 2025-01-14 | 10.9 | 9 | 51% | +1456% | +199% | 40% | -48% | -23% | +105% | +26% |
| EVO.ST | 2017-02-21 → 2024-05-03 | 7.2 | 4 | 59% | +1437% | +715% | 77% | -64% | -10% | +415% | +22% |
| RMS.PA | 2010-11-08 → 2025-07-23 | 14.7 | 16 | 51% | +1406% | +90% | 24% | -46% | -15% | +45% | +13% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 65; median capture 29%, median share of time held 41%, median round trips 6, median re-buy price vs the previous exit +30.5% (100% of re-entries above the exit price), median worst stock drawdown in the span -56% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CSU.TO | 2009-05-08 → 2025-07-23 | 16.2 | 7 | 53% | +14338% | +1642% | 57% | -30% | +1% | +429% | +17% |
| 2382.HK | 2012-03-02 → 2022-01-20 | 9.9 | 6 | 53% | +9097% | +936% | 52% | -64% | -11% | +307% | +35% |
| TDG | 2008-01-03 → 2024-11-27 | 16.9 | 6 | 31% | +6968% | +166% | 23% | -63% | -10% | +127% | +58% |
| AVGO | 2014-10-20 → 2026-08-20 | 11.8 | 3 | 31% | +6125% | +162% | 23% | -48% | -12% | +234% | +853% |
| NFLX | 2010-02-03 → 2021-04-27 | 11.2 | 6 | 50% | +5612% | +445% | 42% | -82% | -28% | +173% | +48% |
| NVDA | 2017-05-16 → 2026-11-05 | 9.5 | 5 | 50% | +5296% | +248% | 31% | -66% | -15% | +151% | +86% |
| SHOP.TO | 2016-07-25 → 2026-12-31 | 10.4 | 6 | 59% | +5097% | +3099% | 88% | -85% | -23% | +884% | +18% |
| LOTB.BR | 2009-04-15 → 2026-12-31 | 17.7 | 6 | 21% | +5064% | +176% | 26% | -38% | -11% | +41% | +5% |
| MELI | 2010-04-19 → 2025-08-14 | 15.3 | 16 | 42% | +4761% | +37% | 8% | -69% | -27% | +75% | +23% |
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 7 | 50% | +4069% | +360% | 41% | -52% | -27% | +172% | +42% |
| REA.AX | 2009-06-11 → 2025-04-30 | 15.9 | 10 | 50% | +4031% | +822% | 60% | -53% | -11% | +175% | +11% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 13 | 41% | +3999% | +29% | 7% | -59% | -27% | +47% | +17% |
| RHM.DE | 2010-12-23 → 2026-02-27 | 15.2 | 2 | 7% | +3345% | -19% | -6% | -65% | -12% | -8% | +4156% |
| AMZN | 2008-01-02 → 2021-08-17 | 13.6 | 9 | 35% | +3268% | +116% | 22% | -64% | -17% | +139% | +28% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 22% | +3042% | +665% | 59% | -72% | +27% | +158% | +125% |
| REGN | 2009-07-29 → 2022-06-08 | 12.9 | 11 | 39% | +2740% | +47% | 12% | -54% | -18% | +109% | +15% |
| BKNG | 2008-05-30 → 2024-08-08 | 16.2 | 6 | 32% | +2436% | +434% | 52% | -66% | -22% | +464% | +20% |
| RMS.PA | 2009-09-14 → 2025-07-23 | 15.9 | 17 | 43% | +2134% | +68% | 17% | -46% | -13% | +43% | +13% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 16% | +2059% | -49% | -22% | -73% | -42% | +34% | +1119% |
| DPLM.L | 2010-11-18 → 2026-11-19 | 16.0 | 16 | 42% | +1904% | -10% | -3% | -48% | -19% | +17% | +16% |
| FTNT | 2010-11-23 → 2023-08-10 | 12.7 | 15 | 49% | +1826% | +76% | 19% | -51% | -19% | +83% | +20% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 29% | +1738% | +12% | 4% | -61% | -5% | +13% | +507% |
| CRM | 2008-02-13 → 2021-12-20 | 13.9 | 13 | 55% | +1668% | +221% | 41% | -70% | -18% | +144% | +19% |
| HEI | 2013-01-30 → 2025-10-31 | 12.8 | 3 | 11% | +1646% | +19% | 6% | -58% | -9% | +23% | +548% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 10 | 53% | +1626% | +77% | 20% | -77% | -20% | +71% | +25% |
| SIKA.SW | 2009-07-31 → 2023-06-26 | 13.9 | 2 | 16% | +1609% | +99% | 24% | -52% | +2% | +95% | +761% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 12 | 58% | +1578% | +232% | 43% | -51% | -14% | +104% | +12% |
| XYZ | 2016-12-13 → 2021-10-05 | 4.8 | 4 | 55% | +1577% | +62% | 17% | -62% | -45% | +317% | +32% |
| DIM.PA | 2015-02-18 → 2021-11-17 | 6.7 | 4 | 34% | +1506% | +84% | 22% | -33% | -7% | +76% | +9% |
| FPH.NZ | 2009-08-05 → 2021-02-05 | 11.5 | 3 | 18% | +1484% | +107% | 26% | -36% | -11% | +117% | +287% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 24, 2009: 34, 2010: 40, 2011: 38, 2012: 53, 2013: 45, 2014: 45, 2015: 61, 2016: 60, 2017: 64, 2018: 69, 2019: 62, 2020: 58, 2021: 80, 2022: 82, 2023: 42, 2024: 58, 2025: 70, 2026: 70. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| TDG | 2008-12-31 | 2025-10-31 | 108 | 2008, 2009, 2010, 2012, 2013, 2014, 2015, 2016, 2017, 2019, 2020, 2024, 2025 |
| CSU.TO | 2010-05-31 | 2025-09-30 | 105 | 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2020, 2021, 2024, 2025 |
| AMZN | 2008-11-28 | 2021-06-30 | 104 | 2008, 2009, 2010, 2011, 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| NFLX | 2010-01-29 | 2020-01-31 | 96 | 2010, 2011, 2012, 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| LOTB.BR | 2008-11-28 | 2025-03-31 | 91 | 2008, 2009, 2010, 2013, 2015, 2016, 2017, 2021, 2022, 2023, 2024, 2025 |
| AXON | 2013-07-31 | 2026-04-30 | 90 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| MELI | 2010-12-31 | 2025-10-31 | 90 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| BKNG | 2008-11-28 | 2025-11-28 | 89 | 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2024, 2025 |
| MPWR | 2009-02-27 | 2025-01-31 | 85 | 2009, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| ANET | 2017-07-31 | 2026-12-31 | 80 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| NVDA | 2017-04-28 | 2026-11-30 | 80 | 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026 |
| SHOP.TO | 2017-12-29 | 2026-10-30 | 76 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| 2382.HK | 2014-04-30 | 2022-01-31 | 74 | 2014, 2015, 2016, 2017, 2018, 2019, 2021, 2022 |
| URI | 2013-01-31 | 2025-11-28 | 73 | 2013, 2014, 2015, 2018, 2022, 2023, 2024, 2025 |
| CPRT | 2008-11-28 | 2024-11-29 | 72 | 2008, 2009, 2017, 2018, 2019, 2020, 2021, 2023, 2024 |
| DXCM | 2014-02-28 | 2022-03-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| AVGO | 2014-11-28 | 2026-12-31 | 68 | 2014, 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| ULTA | 2010-08-31 | 2023-05-31 | 65 | 2010, 2011, 2012, 2013, 2016, 2017, 2022, 2023 |
| ADBE | 2016-08-31 | 2021-12-31 | 65 | 2016, 2017, 2018, 2019, 2020, 2021 |
| REGN | 2011-10-31 | 2024-03-29 | 64 | 2011, 2012, 2013, 2014, 2015, 2016, 2023, 2024 |
| FTNT | 2012-06-29 | 2023-10-31 | 64 | 2012, 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2023 |
| PANW | 2015-06-30 | 2025-08-29 | 63 | 2015, 2016, 2019, 2020, 2022, 2023, 2024, 2025 |
| GMAB.CO | 2014-01-31 | 2022-02-28 | 63 | 2014, 2015, 2016, 2017, 2018, 2021, 2022 |
| REA.AX | 2010-01-29 | 2015-03-31 | 63 | 2010, 2011, 2012, 2013, 2014, 2015 |
| NOW | 2015-04-30 | 2025-09-30 | 62 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| RMS.PA | 2008-11-28 | 2024-11-29 | 62 | 2008, 2009, 2010, 2012, 2013, 2021, 2022, 2023, 2024 |
| 0700.HK | 2014-01-31 | 2019-01-31 | 61 | 2014, 2015, 2016, 2017, 2018, 2019 |
| DOL.TO | 2013-02-28 | 2026-04-30 | 61 | 2013, 2014, 2016, 2017, 2018, 2023, 2024, 2025, 2026 |
| AAPL | 2008-11-28 | 2016-03-31 | 60 | 2008, 2009, 2010, 2011, 2012, 2013, 2015, 2016 |
| VEEV | 2017-02-28 | 2022-01-31 | 60 | 2017, 2018, 2019, 2020, 2021, 2022 |
| EVO.ST | 2017-10-31 | 2022-08-31 | 59 | 2017, 2018, 2019, 2020, 2021, 2022 |
| META | 2015-01-30 | 2026-03-31 | 57 | 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| ERF.PA | 2012-05-31 | 2022-05-31 | 57 | 2012, 2013, 2014, 2017, 2018, 2021, 2022 |
| ISRG | 2008-11-28 | 2025-08-29 | 54 | 2008, 2009, 2012, 2013, 2017, 2018, 2019, 2020, 2024, 2025 |
| TSLA | 2013-11-29 | 2023-01-31 | 53 | 2013, 2014, 2015, 2016, 2020, 2021, 2022, 2023 |
| NVMI.TA | 2017-12-29 | 2026-09-30 | 52 | 2017, 2018, 2019, 2021, 2022, 2025, 2026 |
| PME.AX | 2021-04-30 | 2026-04-30 | 52 | 2021, 2022, 2023, 2024, 2025, 2026 |
| BEAN.SW | 2010-04-30 | 2026-10-30 | 52 | 2010, 2011, 2012, 2020, 2021, 2026 |
| GILD | 2008-11-28 | 2016-02-29 | 51 | 2008, 2009, 2010, 2013, 2014, 2015, 2016 |
| NEM.DE | 2015-10-30 | 2020-11-30 | 50 | 2015, 2016, 2017, 2018, 2019, 2020 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 16, 2009: 22, 2010: 27, 2011: 24, 2012: 30, 2013: 31, 2014: 35, 2015: 51, 2016: 49, 2017: 44, 2018: 43, 2019: 45, 2020: 40, 2021: 57, 2022: 53, 2023: 23, 2024: 35, 2025: 48, 2026: 47. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| CSU.TO | 2010-05-31 | 2025-09-30 | 105 | 2010, 2011, 2012, 2013, 2014, 2015, 2016, 2017, 2020, 2021, 2024, 2025 |
| AMZN | 2008-11-28 | 2021-06-30 | 104 | 2008, 2009, 2010, 2011, 2013, 2016, 2017, 2018, 2019, 2020, 2021 |
| NFLX | 2010-01-29 | 2020-01-31 | 96 | 2010, 2011, 2012, 2014, 2015, 2016, 2017, 2018, 2019, 2020 |
| MELI | 2010-12-31 | 2025-10-31 | 90 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025 |
| BKNG | 2008-11-28 | 2024-12-31 | 76 | 2008, 2009, 2010, 2011, 2012, 2013, 2014, 2024 |
| 2382.HK | 2014-04-30 | 2022-01-31 | 74 | 2014, 2015, 2016, 2017, 2018, 2019, 2021, 2022 |
| AXON | 2014-11-28 | 2026-04-30 | 74 | 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| DXCM | 2014-02-28 | 2022-03-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| TDG | 2012-01-31 | 2025-10-31 | 70 | 2012, 2013, 2014, 2015, 2016, 2017, 2025 |
| SHOP.TO | 2018-10-31 | 2026-10-30 | 66 | 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| ANET | 2017-07-31 | 2026-12-31 | 64 | 2017, 2018, 2019, 2024, 2025, 2026 |
| NVDA | 2017-07-31 | 2026-11-30 | 63 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| REA.AX | 2010-01-29 | 2015-03-31 | 63 | 2010, 2011, 2012, 2013, 2014, 2015 |
| LOTB.BR | 2016-03-31 | 2025-03-31 | 63 | 2016, 2017, 2021, 2022, 2023, 2024, 2025 |
| AAPL | 2008-11-28 | 2016-03-31 | 60 | 2008, 2009, 2010, 2011, 2012, 2013, 2015, 2016 |
| NOW | 2015-07-31 | 2025-09-30 | 59 | 2015, 2016, 2018, 2019, 2020, 2021, 2022, 2025 |
| ULTA | 2010-08-31 | 2017-09-29 | 58 | 2010, 2011, 2012, 2013, 2016, 2017 |
| ERF.PA | 2012-05-31 | 2022-05-31 | 57 | 2012, 2013, 2014, 2017, 2018, 2021, 2022 |
| VEEV | 2017-05-31 | 2022-01-31 | 57 | 2017, 2018, 2019, 2020, 2021, 2022 |
| AVGO | 2015-04-30 | 2026-12-31 | 57 | 2015, 2016, 2017, 2018, 2025, 2026 |
| MPWR | 2015-06-30 | 2022-11-30 | 53 | 2015, 2016, 2017, 2018, 2021, 2022 |
| TSLA | 2013-11-29 | 2023-01-31 | 53 | 2013, 2014, 2015, 2016, 2020, 2021, 2022, 2023 |
| PME.AX | 2021-04-30 | 2026-04-30 | 52 | 2021, 2022, 2023, 2024, 2025, 2026 |
| EVO.ST | 2018-07-31 | 2022-08-31 | 50 | 2018, 2019, 2020, 2021, 2022 |
| FTNT | 2015-11-30 | 2023-10-31 | 50 | 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| FIX | 2023-02-28 | 2026-12-31 | 47 | 2023, 2024, 2025, 2026 |
| 0700.HK | 2015-04-30 | 2019-01-31 | 46 | 2015, 2016, 2017, 2018, 2019 |
| INCY | 2011-10-31 | 2026-12-31 | 45 | 2011, 2012, 2014, 2015, 2016, 2017, 2026 |
| NTRA | 2021-01-29 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| ADBE | 2018-02-28 | 2021-08-31 | 43 | 2018, 2019, 2020, 2021 |
| DPLM.L | 2011-05-31 | 2026-12-31 | 42 | 2011, 2012, 2013, 2014, 2026 |
| UTHR | 2008-11-28 | 2015-12-31 | 41 | 2008, 2009, 2010, 2014, 2015 |
| FTAI | 2018-06-29 | 2026-10-30 | 41 | 2018, 2024, 2025, 2026 |
| SMCI | 2011-09-30 | 2025-08-29 | 41 | 2011, 2012, 2015, 2016, 2024, 2025 |
| REGN | 2012-12-31 | 2016-03-31 | 40 | 2012, 2013, 2014, 2015, 2016 |
| CRM | 2008-11-28 | 2020-06-30 | 39 | 2008, 2010, 2011, 2012, 2019, 2020 |
| XYZ | 2018-10-31 | 2022-05-31 | 39 | 2018, 2019, 2020, 2021, 2022 |
| TEAM | 2018-12-31 | 2022-02-28 | 39 | 2018, 2019, 2020, 2021, 2022 |
| PGHN.SW | 2016-05-31 | 2022-03-31 | 38 | 2016, 2017, 2018, 2021, 2022 |
| ILMN | 2008-11-28 | 2016-02-29 | 38 | 2008, 2009, 2010, 2014, 2015, 2016 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 9, 2009: 17, 2010: 15, 2011: 15, 2012: 18, 2013: 21, 2014: 20, 2015: 21, 2016: 22, 2017: 21, 2018: 21, 2019: 16, 2020: 17, 2021: 15, 2022: 22, 2023: 21, 2024: 19, 2025: 21, 2026: 17. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NFLX | 2010-01-29 | 2019-04-30 | 53 | 2010, 2011, 2014, 2015, 2016, 2017, 2018, 2019 |
| BKNG | 2008-11-28 | 2013-11-29 | 47 | 2008, 2009, 2010, 2011, 2012, 2013 |
| 2382.HK | 2014-04-30 | 2018-11-30 | 45 | 2014, 2015, 2016, 2017, 2018 |
| CSU.TO | 2010-06-30 | 2016-05-31 | 45 | 2010, 2011, 2012, 2013, 2014, 2015, 2016 |
| DXCM | 2014-02-28 | 2020-09-30 | 41 | 2014, 2015, 2016, 2019, 2020 |
| TSLA | 2013-11-29 | 2022-09-30 | 39 | 2013, 2014, 2015, 2020, 2021, 2022 |
| FIX | 2023-02-28 | 2026-12-31 | 38 | 2023, 2024, 2025, 2026 |
| ULTA | 2010-09-30 | 2017-01-31 | 38 | 2010, 2011, 2012, 2013, 2016, 2017 |
| SHOP.TO | 2018-10-31 | 2021-11-30 | 38 | 2018, 2019, 2020, 2021 |
| NVDA | 2017-07-31 | 2025-09-30 | 37 | 2017, 2018, 2021, 2022, 2024, 2025 |
| REA.AX | 2010-01-29 | 2014-08-29 | 37 | 2010, 2011, 2013, 2014 |
| AMZN | 2008-12-31 | 2018-08-31 | 35 | 2008, 2009, 2010, 2011, 2016, 2017, 2018 |
| MELI | 2010-12-31 | 2021-02-26 | 30 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021 |
| AAPL | 2008-11-28 | 2012-11-30 | 29 | 2008, 2009, 2010, 2011, 2012 |
| AXON | 2014-12-31 | 2025-06-30 | 29 | 2014, 2015, 2019, 2020, 2024, 2025 |
| HTHT | 2016-11-30 | 2019-03-29 | 28 | 2016, 2017, 2018, 2019 |
| ANET | 2017-08-31 | 2024-12-31 | 27 | 2017, 2018, 2024 |
| EVO.ST | 2018-07-31 | 2022-02-28 | 27 | 2018, 2020, 2021, 2022 |
| ILMN | 2008-11-28 | 2015-08-31 | 26 | 2008, 2009, 2014, 2015 |
| VEEV | 2017-05-31 | 2020-07-31 | 25 | 2017, 2018, 2019, 2020 |
| PLTR | 2024-10-31 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| FTAI | 2024-01-31 | 2026-02-27 | 23 | 2024, 2025, 2026 |
| FTNT | 2019-11-29 | 2023-06-30 | 23 | 2019, 2020, 2021, 2022, 2023 |
| ERF.PA | 2012-05-31 | 2014-03-31 | 23 | 2012, 2013, 2014 |
| TWLO | 2019-04-30 | 2020-11-30 | 20 | 2019, 2020 |
| CMG | 2010-12-31 | 2012-07-31 | 20 | 2010, 2011, 2012 |
| PME.AX | 2022-06-30 | 2025-08-29 | 19 | 2022, 2023, 2024, 2025 |
| CRDO | 2025-05-30 | 2026-10-30 | 18 | 2025, 2026 |
| AVGO | 2015-04-30 | 2016-09-30 | 18 | 2015, 2016 |
| XYZ | 2018-10-31 | 2021-10-29 | 18 | 2018, 2019, 2021 |
| TEAM | 2018-12-31 | 2020-05-29 | 18 | 2018, 2019, 2020 |
| REGN | 2012-12-31 | 2015-01-30 | 18 | 2012, 2013, 2014, 2015 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| RMS.PA | 2012-02-29 | 2024-04-30 | 17 | 2012, 2023, 2024 |
| SMCI | 2015-02-27 | 2025-03-31 | 17 | 2015, 2016, 2024, 2025 |
| INCY | 2014-08-29 | 2015-11-30 | 16 | 2014, 2015 |
| TFII.TO | 2012-10-31 | 2023-03-31 | 16 | 2012, 2013, 2022, 2023 |
| LOTB.BR | 2016-08-31 | 2024-02-29 | 15 | 2016, 2017, 2022, 2023, 2024 |
| TDG | 2012-05-31 | 2013-07-31 | 15 | 2012, 2013 |
| INSM | 2025-01-31 | 2026-04-30 | 15 | 2025, 2026 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 9, 2009: 17, 2010: 15, 2011: 15, 2012: 18, 2013: 21, 2014: 20, 2015: 21, 2016: 22, 2017: 21, 2018: 21, 2019: 16, 2020: 17, 2021: 15, 2022: 22, 2023: 21, 2024: 19, 2025: 21, 2026: 17. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NFLX | 2010-01-29 | 2019-04-30 | 53 | 2010, 2011, 2014, 2015, 2016, 2017, 2018, 2019 |
| BKNG | 2008-11-28 | 2013-11-29 | 47 | 2008, 2009, 2010, 2011, 2012, 2013 |
| 2382.HK | 2014-04-30 | 2018-11-30 | 45 | 2014, 2015, 2016, 2017, 2018 |
| CSU.TO | 2010-06-30 | 2016-05-31 | 45 | 2010, 2011, 2012, 2013, 2014, 2015, 2016 |
| DXCM | 2014-02-28 | 2020-09-30 | 41 | 2014, 2015, 2016, 2019, 2020 |
| TSLA | 2013-11-29 | 2022-09-30 | 39 | 2013, 2014, 2015, 2020, 2021, 2022 |
| FIX | 2023-02-28 | 2026-12-31 | 38 | 2023, 2024, 2025, 2026 |
| ULTA | 2010-09-30 | 2017-01-31 | 38 | 2010, 2011, 2012, 2013, 2016, 2017 |
| SHOP.TO | 2018-10-31 | 2021-11-30 | 38 | 2018, 2019, 2020, 2021 |
| NVDA | 2017-07-31 | 2025-09-30 | 37 | 2017, 2018, 2021, 2022, 2024, 2025 |
| REA.AX | 2010-01-29 | 2014-08-29 | 37 | 2010, 2011, 2013, 2014 |
| AMZN | 2008-12-31 | 2018-08-31 | 35 | 2008, 2009, 2010, 2011, 2016, 2017, 2018 |
| MELI | 2010-12-31 | 2021-02-26 | 30 | 2010, 2011, 2012, 2017, 2018, 2019, 2020, 2021 |
| AAPL | 2008-11-28 | 2012-11-30 | 29 | 2008, 2009, 2010, 2011, 2012 |
| AXON | 2014-12-31 | 2025-06-30 | 29 | 2014, 2015, 2019, 2020, 2024, 2025 |
| HTHT | 2016-11-30 | 2019-03-29 | 28 | 2016, 2017, 2018, 2019 |
| ANET | 2017-08-31 | 2024-12-31 | 27 | 2017, 2018, 2024 |
| EVO.ST | 2018-07-31 | 2022-02-28 | 27 | 2018, 2020, 2021, 2022 |
| ILMN | 2008-11-28 | 2015-08-31 | 26 | 2008, 2009, 2014, 2015 |
| VEEV | 2017-05-31 | 2020-07-31 | 25 | 2017, 2018, 2019, 2020 |
| PLTR | 2024-10-31 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| FTAI | 2024-01-31 | 2026-02-27 | 23 | 2024, 2025, 2026 |
| FTNT | 2019-11-29 | 2023-06-30 | 23 | 2019, 2020, 2021, 2022, 2023 |
| ERF.PA | 2012-05-31 | 2014-03-31 | 23 | 2012, 2013, 2014 |
| TWLO | 2019-04-30 | 2020-11-30 | 20 | 2019, 2020 |
| CMG | 2010-12-31 | 2012-07-31 | 20 | 2010, 2011, 2012 |
| PME.AX | 2022-06-30 | 2025-08-29 | 19 | 2022, 2023, 2024, 2025 |
| CRDO | 2025-05-30 | 2026-10-30 | 18 | 2025, 2026 |
| AVGO | 2015-04-30 | 2016-09-30 | 18 | 2015, 2016 |
| XYZ | 2018-10-31 | 2021-10-29 | 18 | 2018, 2019, 2021 |
| TEAM | 2018-12-31 | 2020-05-29 | 18 | 2018, 2019, 2020 |
| REGN | 2012-12-31 | 2015-01-30 | 18 | 2012, 2013, 2014, 2015 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| RMS.PA | 2012-02-29 | 2024-04-30 | 17 | 2012, 2023, 2024 |
| SMCI | 2015-02-27 | 2025-03-31 | 17 | 2015, 2016, 2024, 2025 |
| INCY | 2014-08-29 | 2015-11-30 | 16 | 2014, 2015 |
| TFII.TO | 2012-10-31 | 2023-03-31 | 16 | 2012, 2013, 2022, 2023 |
| LOTB.BR | 2016-08-31 | 2024-02-29 | 15 | 2016, 2017, 2022, 2023, 2024 |
| TDG | 2012-05-31 | 2013-07-31 | 15 | 2012, 2013 |
| INSM | 2025-01-31 | 2026-04-30 | 15 | 2025, 2026 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2007: 0, 2008: 10, 2009: 21, 2010: 17, 2011: 20, 2012: 18, 2013: 18, 2014: 20, 2015: 21, 2016: 19, 2017: 22, 2018: 19, 2019: 17, 2020: 17, 2021: 19, 2022: 29, 2023: 26, 2024: 23, 2025: 18, 2026: 18. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NVDA | 2017-04-28 | 2025-03-31 | 48 | 2017, 2018, 2021, 2022, 2023, 2024, 2025 |
| NFLX | 2010-01-29 | 2019-03-29 | 48 | 2010, 2011, 2014, 2015, 2016, 2017, 2018, 2019 |
| SHOP.TO | 2017-12-29 | 2021-11-30 | 47 | 2017, 2018, 2019, 2020, 2021 |
| BKNG | 2008-11-28 | 2012-06-29 | 42 | 2008, 2009, 2010, 2011, 2012 |
| TSLA | 2013-11-29 | 2022-09-30 | 39 | 2013, 2014, 2015, 2020, 2021, 2022 |
| ULTA | 2010-11-30 | 2023-04-28 | 39 | 2010, 2011, 2012, 2013, 2016, 2017, 2022, 2023 |
| ANET | 2017-08-31 | 2024-07-31 | 39 | 2017, 2018, 2022, 2023, 2024 |
| DXCM | 2014-02-28 | 2020-09-30 | 38 | 2014, 2015, 2016, 2019, 2020 |
| 2382.HK | 2014-04-30 | 2018-08-31 | 37 | 2014, 2015, 2016, 2017, 2018 |
| GMAB.CO | 2014-01-31 | 2017-09-29 | 37 | 2014, 2015, 2016, 2017 |
| FIX | 2023-02-28 | 2026-11-30 | 33 | 2023, 2024, 2025, 2026 |
| REA.AX | 2010-01-29 | 2014-05-30 | 32 | 2010, 2011, 2013, 2014 |
| AMZN | 2008-12-31 | 2017-04-28 | 28 | 2008, 2009, 2010, 2011, 2016, 2017 |
| REGN | 2011-10-31 | 2023-09-29 | 28 | 2011, 2012, 2013, 2014, 2023 |
| HTHT | 2016-11-30 | 2019-03-29 | 27 | 2016, 2017, 2018, 2019 |
| AXON | 2013-08-30 | 2024-05-31 | 27 | 2013, 2014, 2015, 2019, 2020, 2024 |
| EVO.ST | 2017-10-31 | 2022-01-31 | 27 | 2017, 2018, 2020, 2021, 2022 |
| PANW | 2015-06-30 | 2023-12-29 | 26 | 2015, 2016, 2022, 2023 |
| GILD | 2008-11-28 | 2014-10-31 | 25 | 2008, 2009, 2013, 2014 |
| PLTR | 2024-10-31 | 2026-12-31 | 24 | 2024, 2025, 2026 |
| AVGO | 2014-11-28 | 2024-12-31 | 23 | 2014, 2015, 2016, 2024 |
| FTAI | 2023-12-29 | 2026-02-27 | 23 | 2023, 2024, 2025, 2026 |
| ILMN | 2008-11-28 | 2015-02-27 | 23 | 2008, 2009, 2014, 2015 |
| ERF.PA | 2012-05-31 | 2014-02-28 | 22 | 2012, 2013, 2014 |
| MELI | 2010-12-31 | 2021-01-29 | 22 | 2010, 2011, 2017, 2018, 2019, 2020, 2021 |
| PNDORA.CO | 2014-03-31 | 2016-05-31 | 22 | 2014, 2015, 2016 |
| TEAM | 2018-08-31 | 2020-05-29 | 21 | 2018, 2019, 2020 |
| CSU.TO | 2011-09-30 | 2015-10-30 | 21 | 2011, 2012, 2013, 2014, 2015 |
| APP | 2024-11-29 | 2026-07-31 | 21 | 2024, 2025, 2026 |
| FTNT | 2012-06-29 | 2023-03-31 | 20 | 2012, 2018, 2019, 2022, 2023 |
| TWLO | 2019-04-30 | 2020-11-30 | 20 | 2019, 2020 |
| WTC.AX | 2018-11-30 | 2023-07-31 | 20 | 2018, 2019, 2022, 2023 |
| TDG | 2009-09-30 | 2020-02-28 | 20 | 2009, 2010, 2012, 2013, 2020 |
| CRDO | 2025-02-28 | 2026-10-30 | 19 | 2025, 2026 |
| NEM.DE | 2015-10-30 | 2017-05-31 | 18 | 2015, 2016, 2017 |
| LOTB.BR | 2009-01-30 | 2023-10-31 | 18 | 2009, 2010, 2016, 2023 |
| ALL.AX | 2016-06-30 | 2017-10-31 | 17 | 2016, 2017 |
| RKLB | 2025-05-30 | 2026-09-30 | 17 | 2025, 2026 |
| URI | 2013-03-29 | 2024-05-31 | 17 | 2013, 2014, 2023, 2024 |
| FFIV | 2010-03-31 | 2011-11-30 | 17 | 2010, 2011 |

**Stock-level V-shape channel** (the storm rule's credit gate — HY OAS +1.5 points since the index peak, then 5% under its 1-month high — with each stock's own confirmation, stop and exit; a fall of 25%+ from the stock's own peak; one trade per stock per episode). Leverage variants: 1x all; 2x on the list's quality top quartile; 2x all; 3x top quartile; 3x top quartile + 2x rest; stop-sized (3x if the stop is within 5%, else 2x).

Episodes for G15.Q75.G67 (names on the list at entry; returns unlevered, per trade):

| Episode (index peak) | Trades | via third / double bottom | Median fall | Median stop gap | Win rate | Avg return | Median return | Stopped | Exit at peak | Kept on at 1x after | Top-quartile names | Median days |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018-08-29 | 26 | 16 / 10 | 38% | 5.6% | 58% | +14.7% | +16.4% | 11 | 13 | 9 | 5 | 68 |
| 2020-02-19 | 44 | 36 / 8 | 38% | 5.6% | 59% | +19.6% | +22.2% | 18 | 25 | 15 | 11 | 22 |
| 2025-02-19 | 38 | 26 / 12 | 42% | 5.0% | 47% | +19.9% | -1.6% | 20 | 17 | 13 | 8 | 44 |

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
| 2018-08-29 | 0700.HK | 53.12 (2018-01-23) | 28.20 (2018-10-30) | 47% | third | 2019-01-10, 36.82 | 0.8% | 2019-01-14, 36.00 | stop | -2.2% |  | 1x |
| 2018-08-29 | STMN.SW | 76.99 (2018-08-14) | 56.56 (2019-01-03) | 27% | third | 2019-01-14, 64.05 | 1.1% | 2019-03-15, 77.33 | peak | +20.7% |  | 1x |
| 2018-08-29 | REA.AX | 62.67 (2018-06-25) | 45.07 (2018-10-25) | 28% | db | 2019-01-16, 49.61 | 6.8% | 2019-07-01, 63.01 | peak | +27.0% |  | 1x |
| 2018-08-29 | SCHW | 52.95 (2018-05-22) | 34.17 (2018-12-24) | 35% | third | 2019-01-17, 41.91 | 3.5% | 2019-02-07, 40.36 | stop | -3.7% |  | 1x |
| 2018-08-29 | P | 26.56 (2018-08-24) | 14.80 (2018-12-24) | 44% | db | 2019-01-18, 17.77 | 13.2% | 2019-06-27, 15.35 | stop | -13.6% |  | 1x |
| 2018-08-29 | CVNA | 12.61 (2018-08-29) | 5.97 (2018-12-21) | 53% | db | 2019-01-24, 7.68 | 21.4% | 2019-04-11, 12.71 | peak | +65.5% |  | 1x |
| 2018-08-29 | 000660.KS | 78.79 (2018-05-23) | 46.13 (2018-12-20) | 41% | db | 2019-01-24, 57.06 | 17.9% | 2020-01-13, 79.97 | peak | +40.1% | yes | 2x |
| 2018-08-29 | RMS.PA | 660.65 (2018-05-22) | 492.58 (2019-01-03) | 25% | third | 2019-01-31, 565.04 | 2.9% | 2019-06-11, 661.20 | peak | +17.0% | yes | 2x |
| 2018-08-29 | META | 215.27 (2018-07-25) | 122.79 (2018-12-24) | 43% | third | 2019-02-01, 164.01 | 6.3% | 2020-01-09, 216.06 | peak | +31.7% |  | 1x |
| 2018-08-29 | BIM.PA | 90.95 (2018-06-14) | 56.52 (2019-01-03) | 38% | third | 2019-02-06, 68.25 | 0.4% | 2019-02-07, 67.99 | stop | -0.4% |  | 1x |
| 2018-08-29 | ALL.AX | 21.56 (2018-07-30) | 13.19 (2018-12-24) | 39% | third | 2019-02-07, 16.07 | 0.5% | 2019-02-08, 15.59 | stop | -3.0% |  | 1x |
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
| 2020-02-19 | MONC.MI | 42.67 (2020-01-16) | 26.25 (2020-03-12) | 38% | db | 2020-03-25, 33.02 | 19.6% | 2020-11-11, 42.90 | peak | +29.9% | yes | 2x |
| 2020-02-19 | CVNA | 21.36 (2020-02-19) | 5.87 (2020-03-20) | 73% | third | 2020-03-26, 11.31 | 2.5% | 2020-03-27, 9.81 | stop | -13.3% |  | 1x |
| 2020-02-19 | ADSK | 210.76 (2020-02-19) | 136.00 (2020-03-12) | 35% | db | 2020-03-26, 160.88 | 11.8% | 2020-03-27, 141.57 | stop | -12.0% | yes | 2x |
| 2020-02-19 | MC.PA | 430.36 (2020-01-17) | 279.10 (2020-03-18) | 35% | third | 2020-03-26, 348.50 | 5.4% | 2020-03-31, 328.50 | stop | -5.7% | yes | 2x |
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
| 2020-02-19 | CSL.AX | 205.89 (2020-02-19) | 140.95 (2020-03-20) | 32% | third | 2020-03-31, 165.82 | 1.9% | 2020-11-16, 209.20 | peak | +26.2% |  | 1x |
| 2020-02-19 | GOOGL | 75.47 (2020-02-19) | 52.17 (2020-03-23) | 31% | db | 2020-04-06, 58.56 | 7.6% | 2020-07-10, 76.17 | peak | +30.1% |  | 1x |
| 2020-02-19 | PGHN.SW | 755.96 (2020-02-19) | 447.55 (2020-03-23) | 41% | third | 2020-04-08, 570.20 | 3.5% | 2020-07-13, 761.33 | peak | +33.5% | yes | 2x |
| 2020-02-19 | WDAY | 224.30 (2019-07-11) | 113.87 (2020-03-18) | 49% | db | 2020-04-08, 142.11 | 18.3% | 2020-08-28, 243.88 | peak | +71.6% |  | 1x |
| 2020-02-19 | META | 220.94 (2020-01-29) | 144.51 (2020-03-16) | 35% | third | 2020-04-09, 173.40 | 2.0% | 2020-04-21, 169.05 | stop | -2.5% |  | 1x |
| 2020-02-19 | STMN.SW | 99.89 (2020-01-22) | 54.38 (2020-03-19) | 46% | third | 2020-04-09, 74.26 | 6.3% | 2020-05-04, 69.38 | stop | -6.6% |  | 1x |
| 2020-02-19 | XYZ | 85.24 (2020-02-19) | 38.09 (2020-03-20) | 55% | third | 2020-04-09, 59.21 | 9.1% | 2020-06-02, 88.00 | peak | +48.6% |  | 1x |
| 2020-02-19 | CRM | 188.73 (2020-02-19) | 121.63 (2020-03-16) | 36% | third | 2020-04-09, 151.23 | 4.8% | 2020-07-06, 193.47 | peak | +27.9% |  | 1x |
| 2020-02-19 | ALL.AX | 23.20 (2020-01-17) | 8.07 (2020-03-23) | 65% | third | 2020-04-15, 14.02 | 6.5% | 2020-04-16, 12.90 | stop | -8.0% |  | 1x |
| 2020-02-19 | NOW | 71.54 (2020-02-19) | 49.91 (2020-04-03) | 30% | third | 2020-04-15, 59.18 | 3.5% | 2020-05-05, 74.13 | peak | +25.3% | yes | 2x |
| 2020-02-19 | SOBI.ST | 23.95 (2019-04-04) | 12.72 (2020-03-23) | 47% | third | 2020-04-15, 16.87 | 2.4% | 2020-09-17, 24.19 | peak | +43.4% |  | 1x |
| 2020-02-19 | INSM | 33.98 (2020-02-05) | 13.63 (2020-03-23) | 60% | db | 2020-04-17, 19.33 | 27.0% | 2020-09-16, 34.50 | peak | +78.5% |  | 1x |
| 2020-02-19 | P | 23.38 (2019-04-03) | 8.76 (2020-03-18) | 63% | third | 2020-04-27, 14.24 | 4.3% | 2020-05-01, 13.37 | stop | -6.1% |  | 1x |
| 2020-02-19 | WTC.AX | 25.83 (2019-09-09) | 5.99 (2020-03-19) | 77% | third | 2020-05-08, 12.74 | 1.1% | 2020-05-12, 12.37 | stop | -2.9% |  | 1x |
| 2020-02-19 | KRX.IR | 65.11 (2020-02-19) | 41.38 (2020-03-19) | 36% | third | 2020-05-08, 51.48 | 4.2% | 2020-07-06, 65.19 | peak | +26.6% |  | 1x |
| 2020-02-19 | FUTU | 17.90 (2019-04-01) | 8.02 (2020-03-23) | 55% | third | 2020-05-11, 11.83 | 4.3% | 2020-06-02, 18.22 | peak | +54.1% |  | 1x |
| 2020-02-19 | EL.PA | 141.09 (2020-01-17) | 90.51 (2020-04-01) | 36% | third | 2020-05-12, 107.44 | 0.1% | 2020-05-13, 103.20 | stop | -3.9% |  | 1x |
| 2020-02-19 | IPN.PA | 130.92 (2019-03-19) | 37.46 (2020-03-18) | 71% | third | 2020-05-21, 69.37 | 1.1% | 2021-05-21, 97.20 | time | +40.1% | yes | 2x |
| 2025-02-19 | CRWD | 113.84 (2025-02-18) | 77.21 (2025-03-10) | 32% | third | 2025-04-11, 94.47 | 5.3% | 2025-05-23, 113.90 | peak | +20.6% |  | 1x |
| 2025-02-19 | AXON | 710.01 (2025-02-18) | 496.65 (2025-02-25) | 30% | third | 2025-04-14, 574.83 | 1.2% | 2025-04-17, 559.53 | stop | -2.7% |  | 1x |
| 2025-02-19 | NTRA | 177.00 (2025-02-05) | 132.23 (2025-04-08) | 25% | third | 2025-04-14, 148.45 | 0.9% | 2025-04-21, 142.23 | stop | -4.2% |  | 1x |
| 2025-02-19 | PLTR | 124.62 (2025-02-18) | 74.01 (2025-04-04) | 41% | third | 2025-04-15, 98.40 | 7.6% | 2025-04-21, 90.80 | stop | -7.7% | yes | 2x |
| 2025-02-19 | ZS | 242.49 (2024-02-27) | 174.67 (2025-04-04) | 28% | third | 2025-04-15, 204.64 | 3.6% | 2025-04-21, 193.70 | stop | -5.3% |  | 1x |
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
| 2025-02-19 | NVDA | 148.80 (2025-01-06) | 93.92 (2025-04-04) | 37% | db | 2025-04-25, 110.55 | 12.7% | 2025-06-25, 153.69 | peak | +39.0% | yes | 2x |
| 2025-02-19 | PME.AX | 187.49 (2025-02-19) | 105.29 (2025-04-07) | 44% | third | 2025-04-25, 133.38 | 0.5% | 2025-07-03, 201.16 | peak | +50.8% | yes | 2x |
| 2025-02-19 | SOFI | 18.03 (2025-01-23) | 9.50 (2025-04-08) | 47% | third | 2025-04-28, 13.20 | 6.5% | 2025-06-30, 18.21 | peak | +38.0% |  | 1x |
| 2025-02-19 | FIX | 547.07 (2025-01-22) | 295.15 (2025-04-04) | 46% | third | 2025-04-28, 392.59 | 3.4% | 2025-07-17, 548.51 | peak | +39.7% |  | 1x |
| 2025-02-19 | RDDT | 225.23 (2025-02-07) | 86.91 (2025-04-04) | 61% | db | 2025-04-29, 122.14 | 27.2% | 2025-08-13, 234.77 | peak | +92.2% |  | 1x |
| 2025-02-19 | FUTU | 123.97 (2024-10-07) | 73.63 (2025-04-10) | 41% | third | 2025-04-30, 90.85 | 0.5% | 2025-07-08, 128.47 | peak | +41.4% |  | 1x |
| 2025-02-19 | CRDO | 85.50 (2025-01-22) | 33.30 (2025-04-04) | 61% | db | 2025-05-02, 48.26 | 27.8% | 2025-06-18, 85.59 | peak | +77.4% |  | 1x |
| 2025-02-19 | ANET | 129.82 (2025-01-22) | 64.37 (2025-04-04) | 50% | third | 2025-05-02, 91.02 | 5.3% | 2025-08-06, 138.78 | peak | +52.5% | yes | 2x |
| 2025-02-19 | NET | 176.50 (2025-02-13) | 97.08 (2025-04-04) | 45% | third | 2025-05-05, 124.64 | 0.9% | 2025-05-06, 122.29 | stop | -1.9% |  | 1x |
| 2025-02-19 | SN | 114.44 (2025-02-13) | 65.64 (2025-04-08) | 43% | third | 2025-05-05, 82.53 | 0.8% | 2025-05-06, 80.08 | stop | -3.0% |  | 1x |
| 2025-02-19 | AFRM | 80.98 (2025-02-18) | 35.75 (2025-04-04) | 56% | third | 2025-05-05, 52.09 | 2.4% | 2025-05-09, 46.41 | stop | -10.9% | yes | 2x |
| 2025-02-19 | BS6.SI | 2.15 (2025-02-19) | 1.25 (2025-04-09) | 42% | third | 2025-05-08, 1.57 | 1.2% | 2025-05-23, 1.52 | stop | -3.1% | yes | 2x |
| 2025-02-19 | DDOG | 168.65 (2024-12-06) | 87.00 (2025-04-08) | 48% | db | 2025-05-08, 109.22 | 18.6% | 2025-11-06, 190.82 | peak | +74.7% | yes | 2x |
| 2025-02-19 | IOT | 60.96 (2025-02-18) | 33.46 (2025-04-04) | 45% | third | 2025-05-09, 43.30 | 1.6% | 2025-06-10, 41.94 | stop | -3.1% |  | 1x |
| 2025-02-19 | ALAB | 145.81 (2024-12-26) | 52.94 (2025-04-04) | 64% | db | 2025-05-12, 80.28 | 32.2% | 2025-08-06, 174.39 | peak | +117.2% |  | 1x |
| 2025-02-19 | PDD | 157.57 (2024-05-24) | 88.35 (2025-04-10) | 44% | third | 2025-05-13, 119.45 | 6.7% | 2025-05-27, 102.98 | stop | -13.8% |  | 1x |
| 2025-02-19 | WTC.AX | 94.29 (2024-10-01) | 45.49 (2025-04-07) | 52% | third | 2025-05-13, 64.85 | 4.8% | 2025-09-03, 61.37 | stop | -5.4% |  | 1x |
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
| PLTR | 2024 | 2021-07-30 | 2023-05-31 | +1347% |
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

- FMP symbols requested: 1070; with income statements: 1069; with ≥ 40 quarters (10y): 954; median first quarter: 2000-03-31; median earnings rows: 78
- Tickers with usable quarters: 1069; median quarters per ticker: 83; earliest usable quarter overall: 1985-01-31

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
