# Backtest — Compounder Score v2.3.0 + state machine

_Run 2027-01-01 17:37 UTC · 181 month-ends 2011-12-30 → 2026-12-31 · 1746 tickers with prices · 694 with FMP fundamentals · universe = current MSCI World + EM constituents (survivorship-biased, see caveats)_


## 1. Does the score rank future returns? (deciles, pooled over all month-ends)

| Decile | n | 1M xSPX | 3M xSPX | 6M xSPX | 12M xSPX | 12M beat SPX | 12M mean | 12M vs scored-universe mean |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 7011 | +0.5% | +1.8% | +4.1% | +8.7% | 52% | +22.0% | +1.6% |
| 2 | 7227 | +0.3% | +0.8% | +1.8% | +4.1% | 52% | +17.4% | -3.0% |
| 3 | 7361 | +0.3% | +0.8% | +1.6% | +3.9% | 51% | +17.2% | -3.3% |
| 4 | 7426 | +0.4% | +1.1% | +2.2% | +5.1% | 53% | +18.5% | -2.1% |
| 5 | 7373 | +0.5% | +1.3% | +2.2% | +4.9% | 54% | +18.2% | -2.2% |
| 6 | 7304 | +0.6% | +1.7% | +3.5% | +7.5% | 55% | +20.9% | +0.4% |
| 7 | 7308 | +0.6% | +1.8% | +3.7% | +8.6% | 57% | +22.0% | +1.5% |
| 8 | 7221 | +0.7% | +2.3% | +4.3% | +8.2% | 54% | +21.6% | +1.1% |
| 9 | 7159 | +0.6% | +1.7% | +4.2% | +9.1% | 57% | +22.5% | +2.0% |
| 10 | 6933 | +1.0% | +3.0% | +5.7% | +11.4% | 56% | +24.7% | +4.4% |

Top decile minus bottom decile, 12M excess return: **+2.7 pp**; rank correlation of decile vs 12M excess: **0.62**.


**Probability of a large 12-month gain** (how often a name goes on to rise ≥50% / ≥100% in the next 12 months):

| Selection | n | P(≥+50%) | P(≥+100%) | P(≤−30%) |
|---|---:|---:|---:|---:|
| All scored names (base rate) | 66852 | 14.3% | 3.4% | 4.5% |
| Score decile 10 | 6391 | 20.9% | 5.1% | 7.0% |
| Score decile 1 | 6493 | 16.3% | 5.2% | 6.2% |
| Score top quintile ∩ buy state | 5222 | 19.0% | 4.8% | 6.0% |
| Score top decile ∩ buy state | 2716 | 19.6% | 5.2% | 7.0% |
| Financials lane top decile ∩ buy state | 451 | 11.1% | 0.9% | 3.1% |
| Current gates proxy | 8494 | 17.9% | 5.2% | 8.3% |
| Inflection (buy state + accelerating growth) | 9468 | 16.7% | 4.4% | 4.9% |
| Score top quintile ∩ buy state OR Inflection | 11620 | 16.5% | 4.1% | 4.9% |
| Buy state, any score (all tickers) | 68038 | 14.8% | 4.0% | 5.9% |

**Top decile 12M excess return by period** (mean / beat rate):

- ≤2019: +13.9% / 61% (n=3310)
- 2020–22: +2.2% / 47% (n=1448)
- 2023–26: +14.6% / 54% (n=1633)

## 2. Does the technical state add timing information?

All tickers (fundamentals or not):

| State | n | 1M xSPX mean / median | 1M beat | 3M xSPX mean / median | 3M beat | 12M xSPX mean / median | 12M beat | 1M vs universe | 12M vs universe |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exit | 97541 | +0.4% / +0.0% | 50% | +1.3% / +0.1% | 50% | +6.0% / -0.3% | 50% | +0.0% | +0.2% |
| Caution | 47425 | +0.2% / -0.0% | 50% | +0.5% / -0.4% | 49% | +2.9% / -1.7% | 47% | -0.1% | -1.7% |
| Ignition | 41 | +1.9% / +0.3% | 54% | +4.9% / +1.7% | 51% | +15.2% / -0.1% | 50% | +1.5% | +11.2% |
| Pullback-buy | 671 | +0.3% / -1.1% | 46% | +3.0% / +0.2% | 51% | +11.7% / -0.6% | 50% | +0.2% | +7.0% |
| Breakout | 9647 | +0.4% / -0.1% | 49% | +1.1% / -0.5% | 49% | +6.2% / -0.4% | 49% | +0.1% | +2.7% |
| Confirmed trend | 63236 | +0.4% / -0.1% | 50% | +1.2% / -0.2% | 50% | +5.7% / -0.4% | 49% | +0.2% | +1.9% |
| Base | 67499 | +0.1% / -0.1% | 49% | +0.4% / -0.4% | 49% | +2.3% / -1.4% | 48% | -0.2% | -1.4% |

Top-quintile Compounder Score only:

| State | n | 1M xSPX | 3M xSPX | 12M xSPX | 12M beat |
|---|---:|---:|---:|---:|---:|
| Exit | 3601 | +1.0% | +2.9% | +11.7% | 58% |
| Caution | 2256 | +0.7% | +2.5% | +10.0% | 56% |
| Breakout | 679 | +0.4% | +0.6% | +9.6% | 53% |
| Confirmed trend | 4814 | +0.8% | +2.3% | +10.7% | 56% |
| Base | 2748 | +0.7% | +1.7% | +7.8% | 56% |

## 3. Portfolios (monthly rebalance, equal weight, 1-month holding, no costs)

Common window: 2011-12-30 → 2026-11-30 (180 months)

| Portfolio | CAGR | Vol | Sharpe | Max DD | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Financials lane: top decile ∩ Buy state | +15.9% | +25.2% | 0.70 | -28.5% | 52% | 3 |
| Financials lane: top quintile ∩ Buy state | +14.6% | +19.1% | 0.81 | -32.4% | 59% | 5 |
| Score top decile | +25.3% | +19.0% | 1.29 | -31.4% | 66% | 38 |
| Score top quintile ∩ Buy state | +22.7% | +19.3% | 1.16 | -28.9% | 64% | 31 |
| Score top decile ∩ Buy state | +22.7% | +19.7% | 1.14 | -27.1% | 65% | 16 |
| Score top decile ∩ Confirmed trend | +24.2% | +20.2% | 1.18 | -24.9% | 66% | 14 |
| Buy state only (all tickers) | +17.8% | +13.9% | 1.25 | -23.1% | 69% | 407 |
| Inflection (buy state + accelerating growth) | +21.9% | +16.7% | 1.28 | -26.3% | 64% | 56 |
| Score top quintile ∩ Buy state OR Inflection | +21.4% | +16.4% | 1.27 | -25.3% | 64% | 69 |
| Current gates proxy (beat≥2Q, rev≥20%) | +27.6% | +18.7% | 1.41 | -20.9% | 66% | 53 |
| 12-1 momentum top decile (all) | +26.5% | +18.4% | 1.38 | -23.7% | 71% | 158 |
| Scored universe (equal weight) | +19.7% | +15.2% | 1.27 | -24.8% | 68% | 399 |
| All tickers (equal weight) | +16.6% | +14.7% | 1.12 | -26.3% | 67% | 1580 |
| Score top decile ∩ Buy state + NDX storm-warning regime | +21.9% | +19.4% | 1.12 | -24.6% | 61% | 16 |
| Score top decile ∩ Confirmed trend + NDX storm-warning regime | +23.0% | +19.9% | 1.15 | -27.3% | 62% | 14 |
| Score top decile + NDX storm-warning regime | +24.2% | +17.8% | 1.32 | -18.4% | 62% | 38 |
| Inflection (buy state + accelerating growth) + NDX storm-warning regime | +21.7% | +16.0% | 1.32 | -19.7% | 61% | 56 |
| Scored universe (equal weight) + NDX storm-warning regime | +19.1% | +13.7% | 1.35 | -18.7% | 64% | 399 |
| Score top decile ∩ Buy state + NDX storm-warning, all-or-nothing | +22.3% | +19.5% | 1.14 | -23.3% | 62% | 16 |
| Score top decile ∩ Confirmed trend + NDX storm-warning, all-or-nothing | +23.4% | +19.9% | 1.16 | -24.9% | 62% | 14 |
| Score top decile + NDX storm-warning, all-or-nothing | +24.8% | +17.9% | 1.34 | -19.8% | 63% | 38 |
| Inflection (buy state + accelerating growth) + NDX storm-warning, all-or-nothing | +21.7% | +16.2% | 1.30 | -21.4% | 61% | 56 |
| Scored universe (equal weight) + NDX storm-warning, all-or-nothing | +19.2% | +14.0% | 1.33 | -23.3% | 65% | 399 |
| S&P 500 | +12.4% | +13.9% | 0.91 | -24.8% | 66% |  |
| S&P 500 + NDX storm-warning regime | +12.3% | +12.5% | 0.99 | -19.1% | 63% |  |
| MSCI ACWI (ETF) | +10.9% | +13.6% | 0.83 | -25.7% | 66% |  |

## 4. Peak detection: did we catch the big runs early, and exit near the top?

An episode = the stock at least doubles within 252 trading days (start = first day from which the doubling happens; peak = the high of the run). A flag 'catches' an episode if it fires at a month-end before half of the eventual gain is made. Exit timing = first month-end after the peak with state Caution or Exit.

Episodes found: **2484** across 1186 tickers (652 episodes in names with fundamentals). Median gain 180%, median length 498 days.

| Flag | Universe | Episodes | Flagged at all | Caught before half the move | Caught in first quarter of the move | Median share of run captured after flag |
|---|---|---:|---:|---:|---:|---:|
| Technical buy state (any) | all tickers | 2484 | 91% | **74%** | 45% | 46% |
| Technical buy state (any) | with fundamentals | 652 | 92% | **75%** | 42% | 44% |
| Score top quintile | with fundamentals | 652 | 51% | **41%** | 34% |  |
| Score top quintile ∩ buy state | with fundamentals | 652 | 44% | **31%** | 17% | 35% |
| Current gates proxy | with fundamentals | 652 | 47% | **32%** | 22% |  |
| Inflection (buy state + accelerating growth) | with fundamentals | 652 | 79% | **56%** | 30% | 36% |
| Score top quintile ∩ buy state OR Inflection | with fundamentals | 652 | 82% | **60%** | 32% | 37% |

**Exit after the peak** (all episodes with a later Caution/Exit, n=2432): median drawdown from peak when the state first turned Caution/Exit **-20%**; median worst drawdown in the 12 months after the peak -41%; episodes with no Caution/Exit within the sample: 2%.


**Catch rate by start year (score top quintile ∩ buy state, names with fundamentals):**

| Year | Episodes | Score ∩ buy state | Inflection | Union | Tech buy state |
|---:|---:|---:|---:|---:|---:|
| 2012 | 34 | 32% | 62% | 62% | 85% |
| 2013 | 15 | 53% | 73% | 73% | 100% |
| 2014 | 7 | 57% | 57% | 86% | 100% |
| 2015 | 9 | 56% | 78% | 78% | 78% |
| 2016 | 35 | 49% | 80% | 83% | 89% |
| 2017 | 23 | 57% | 74% | 87% | 91% |
| 2018 | 13 | 69% | 100% | 100% | 100% |
| 2019 | 33 | 58% | 79% | 88% | 91% |
| 2020 | 207 | 16% | 48% | 51% | 70% |
| 2021 | 8 | 0% | 0% | 0% | 12% |
| 2022 | 76 | 37% | 50% | 53% | 61% |
| 2023 | 50 | 36% | 72% | 72% | 80% |
| 2024 | 48 | 42% | 48% | 58% | 75% |
| 2025 | 83 | 19% | 52% | 54% | 78% |
| 2026 | 11 | 0% | 0% | 0% | 0% |

**The 25 largest episodes (names with fundamentals):**

| Ticker | Start | Peak | Gain | Score+state flag | Captured | Inflection flag | Captured | Union caught | Exit drawdown |
|---|---|---|---:|---|---:|---|---:|---|---:|
| SHOP.TO | 2016-01-13 | 2021-11-19 | +7789% | 2018-02-28 | 14% | 2016-07-31 | 63% | yes | -20% |
| SMCI | 2020-03-18 | 2024-03-13 | +7335% | 2022-08-31 | 24% | 2021-02-28 | 48% | yes | -34% |
| FIX | 2020-04-21 | 2026-06-22 | +7141% | 2021-01-31 | 52% | 2021-01-31 | 52% | yes | -25% |
| SNDK | 2025-02-13 | 2026-06-25 | +6386% | 2026-05-31 | 1% | 2026-01-30 | 5% | yes | -48% |
| VIPS | 2012-03-23 | 2015-04-10 | +5355% | 2013-03-31 | 17% | 2013-03-31 | 17% | yes | -26% |
| CLS.TO | 2022-10-06 | 2026-06-02 | +5036% | 2024-04-30 | 19% | 2023-07-31 | 41% | yes | -30% |
| VRT | 2022-06-30 | 2026-05-14 | +4496% | 2023-10-31 | 19% | 2023-04-30 | 54% | yes | -36% |
| APP | 2022-10-19 | 2025-09-30 | +4020% | 2024-02-29 | 27% | 2023-07-31 | 54% | yes | -34% |
| SE | 2018-05-09 | 2021-10-19 | +3449% | 2019-06-30 | 29% | 2019-02-28 | 47% | yes | -22% |
| CVNA | 2017-04-28 | 2021-08-10 | +3234% | – |  | 2018-04-30 | 41% | yes | -18% |
| RKLB | 2023-12-07 | 2026-05-27 | +3096% | 2025-12-31 | 4% | 2024-09-30 | 47% | yes | -32% |
| CRDO | 2023-02-17 | 2026-06-22 | +3035% | 2025-06-30 | 7% | 2024-02-29 | 43% | yes | -32% |
| BE | 2024-01-30 | 2026-06-22 | +2944% | 2025-10-31 | 5% | 2025-10-31 | 5% | yes | -40% |
| ATI | 2020-03-16 | 2026-08-17 | +2794% | – |  | 2020-12-31 | 46% | yes | -29% |
| PLTR | 2022-08-24 | 2025-11-03 | +2458% | 2023-05-31 | 53% | 2023-05-31 | 53% | yes | -29% |
| CRS | 2022-07-05 | 2026-07-06 | +2365% | – |  | 2023-01-31 | 51% | yes | -37% |
| LITE | 2024-02-28 | 2026-10-06 | +2303% | 2026-09-30 | 1% | 2024-07-31 | 91% | yes | -26% |
| PWR | 2020-03-09 | 2026-05-06 | +2297% | – |  | 2020-10-30 | 51% | yes | -15% |
| TSLA | 2019-03-25 | 2021-11-04 | +2261% | 2020-10-30 | 10% | 2020-04-30 | 30% | yes | -24% |
| ARGX.BR | 2017-02-20 | 2021-02-11 | +2235% | – |  | 2020-05-31 | 4% | no | -27% |
| CVNA | 2022-09-27 | 2026-01-22 | +1827% | – |  | 2024-05-31 | 21% | yes | -30% |
| FUTU | 2019-08-14 | 2021-02-16 | +1810% | 2020-05-31 | 60% | 2020-05-31 | 60% | yes | -26% |
| TEAM | 2016-12-30 | 2021-10-29 | +1803% | 2017-04-30 | 68% | 2017-04-30 | 68% | yes | -17% |
| HOOD | 2023-05-19 | 2025-10-03 | +1655% | 2025-02-28 | 12% | 2023-07-31 | 64% | yes | -24% |
| TTWO | 2012-08-01 | 2018-08-29 | +1629% | 2014-02-28 | 36% | 2013-02-28 | 51% | yes | -19% |
| VEEV | 2016-02-05 | 2021-08-05 | +1419% | 2016-05-31 | 66% | 2016-05-31 | 66% | yes | -15% |
| TWLO | 2017-08-21 | 2021-02-18 | +1418% | 2019-07-31 | 15% | 2018-03-30 | 75% | yes | -17% |
| NVDA | 2015-07-24 | 2018-09-04 | +1395% | 2016-11-30 | 15% | 2016-11-30 | 15% | yes | -26% |
| WDC | 2024-11-24 | 2026-06-18 | +1393% | 2026-01-30 | 14% | 2025-07-31 | 61% | yes | -40% |
| AMD | 2017-11-02 | 2021-11-29 | +1392% | 2018-07-31 | 56% | 2018-08-31 | 39% | yes | -29% |

## 7. Daily cadence — buy the day the confirmation prints (vs acting at month-ends)

Membership = top decile of the Compounder Score at the last month-end (core lane); entries and exits are evaluated every trading day on the daily state machine; each new position takes an equal share of the book; weights then either drift (buy and hold) or are reset to equal weight at every month-end (as the monthly backtest did); the NDX storm-warning exposure known at the previous close scales each day's return (breaker variants, for the 5-day and month-end cadences: storm only; storm × half size while the S&P 500 is under its 200-day average; storm × out while under it; the trend rule alone; none); no costs. Cadences: act the day the state flips; act once the buy state has held 3 or 5 days (exit once Caution/Exit has held as long); act only on fresh Breakout / Pullback-buy / Ignition events (not the Confirmed-trend flip); or act only on month-end days, as the monthly backtest did.

| Rule (weights or gated screen) | Cadence | Exit | Weights held | Breaker | CAGR | Max DD (daily) | DD date | Sharpe | Trades | Win rate | Avg trade | Median | +50% | −30% | Days held (median / mean, calendar) | Avg positions | List size |
|---|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | Caution/Exit | drift | storm | +25.2% | -39.0% | 2026-11-20 | 1.07 | 1062 | 37% | +7.3% | -2.8% | 7% | 0% | 57 / 96 | 18.7 | 31 |
| G15.Q75.G67 | daily | Caution/Exit | monthly EW | storm | +24.4% | -37.7% | 2026-11-20 | 1.07 | 1062 | 37% | +7.3% | -2.8% | 7% | 0% | 57 / 96 | 18.7 | 31 |
| G15.Q75.G67 | daily | Caution/Exit or TCB L3 | monthly EW | storm | +25.2% | -32.9% | 2026-11-20 | 1.09 | 933 | 39% | +8.1% | -2.3% | 7% | 0% | 74 / 105 | 17.9 | 31 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | drift | storm | +28.4% | -35.5% | 2026-11-20 | 1.17 | 627 | 44% | +12.4% | -2.2% | 11% | 1% | 101 / 146 | 16.7 | 31 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit | monthly EW | storm | +27.4% | -33.2% | 2026-11-20 | 1.17 | 627 | 44% | +12.4% | -2.2% | 11% | 1% | 101 / 146 | 16.7 | 31 |
| G15.Q75.G67 | daily, 3-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +25.6% | -28.5% | 2025-04-07 | 1.12 | 560 | 44% | +11.0% | -2.2% | 11% | 0% | 104 / 148 | 15.1 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | drift | storm | +27.8% | -31.9% | 2026-11-20 | 1.14 | 505 | 48% | +15.5% | -1.2% | 12% | 2% | 129 / 178 | 16.5 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm | +27.0% | -30.2% | 2026-11-20 | 1.15 | 505 | 48% | +15.5% | -1.2% | 12% | 2% | 129 / 178 | 16.5 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or TCB L3 | monthly EW | storm | +24.7% | -28.0% | 2026-11-23 | 1.07 | 475 | 47% | +12.9% | -1.7% | 11% | 0% | 122 / 170 | 14.7 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G30.Q75 | +26.6% | -27.9% | 2023-05-02 | 1.19 | 622 | 47% | +14.9% | -1.4% | 12% | 1% | 130 / 179 | 20.4 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, sticky re-entry G40.Q75 | +26.2% | -27.9% | 2023-05-02 | 1.18 | 631 | 48% | +15.0% | -1.2% | 12% | 1% | 129 / 179 | 20.7 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core relative strength + 2 of 3 | +23.6% | -30.4% | 2026-11-20 | 1.08 | 500 | 50% | +26.2% | +0.1% | 15% | 4% | 187 / 323 | 29.5 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +24.9% | -31.0% | 2023-05-02 | 1.09 | 474 | 49% | +22.0% | -0.4% | 15% | 3% | 167 / 283 | 24.5 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +25.6% | -32.9% | 2026-11-20 | 1.07 | 502 | 49% | +18.0% | -0.3% | 14% | 3% | 148 / 211 | 19.4 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +25.9% | -30.9% | 2026-11-20 | 1.10 | 506 | 49% | +18.1% | -0.7% | 14% | 3% | 146 / 205 | 19.0 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +26.1% | -31.5% | 2026-11-20 | 1.11 | 529 | 48% | +17.5% | -1.6% | 13% | 3% | 146 / 198 | 19.2 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend half | +23.7% | -27.8% | 2026-11-20 | 1.10 | 505 | 48% | +15.5% | -1.2% | 12% | 2% | 129 / 178 | 16.5 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + trend out | +20.1% | -32.0% | 2019-10-02 | 0.99 | 505 | 48% | +15.5% | -1.2% | 12% | 2% | 129 / 178 | 16.5 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | trend half | +24.9% | -28.4% | 2018-12-24 | 1.12 | 505 | 48% | +15.5% | -1.2% | 12% | 2% | 129 / 178 | 16.5 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | none | +29.0% | -35.2% | 2022-06-13 | 1.12 | 505 | 48% | +15.5% | -1.2% | 12% | 2% | 129 / 178 | 16.5 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.5x150d | monthly EW | storm | +21.3% | -39.8% | 2026-11-20 | 1.01 | 524 | 50% | +10.1% | -0.2% | 9% | 2% | 96 / 148 | 14.2 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit or parabolic 1.8x150d | monthly EW | storm | +25.8% | -28.9% | 2026-11-20 | 1.13 | 517 | 48% | +12.6% | -1.3% | 12% | 2% | 118 / 167 | 15.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while extended | monthly EW | storm | +27.3% | -30.2% | 2026-11-20 | 1.14 | 423 | 44% | +14.3% | -2.6% | 12% | 2% | 112 / 166 | 12.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; no entry while parabolic 1.5x150d | monthly EW | storm | +26.1% | -29.7% | 2026-03-30 | 1.13 | 488 | 48% | +14.8% | -0.8% | 12% | 2% | 128 / 178 | 15.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 3 per industry | monthly EW | storm | +26.8% | -29.3% | 2026-11-20 | 1.17 | 451 | 48% | +15.6% | -1.4% | 12% | 1% | 129 / 178 | 14.7 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 2 per industry | monthly EW | storm | +25.9% | -29.5% | 2026-11-25 | 1.13 | 405 | 47% | +15.6% | -1.5% | 12% | 1% | 126 / 176 | 13.1 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 5 per sector | monthly EW | storm | +26.5% | -28.9% | 2023-05-02 | 1.14 | 387 | 49% | +16.4% | -0.4% | 12% | 1% | 133 / 181 | 12.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals excluded | monthly EW | storm | +24.9% | -29.9% | 2023-02-24 | 1.09 | 460 | 48% | +15.8% | -0.8% | 12% | 2% | 130 / 179 | 15.1 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: turn add-on | monthly EW | storm | +28.8% | -34.1% | 2026-11-20 | 1.20 | 552 | 49% | +16.3% | -0.6% | 12% | 2% | 132 / 181 | 18.3 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on | monthly EW | storm | +29.6% | -34.6% | 2026-11-20 | 1.23 | 664 | 48% | +16.9% | -0.9% | 13% | 1% | 130 / 178 | 21.6 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle only | monthly EW | storm | +28.8% | -33.2% | 2026-11-20 | 1.22 | 647 | 48% | +16.6% | -1.2% | 13% | 1% | 128 / 177 | 21.0 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: peak exit | monthly EW | storm | +26.4% | -30.5% | 2026-11-20 | 1.14 | 497 | 48% | +15.4% | -0.8% | 12% | 2% | 126 / 176 | 16.0 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic trail 1.8x/-12% | monthly EW | storm | +26.3% | -30.3% | 2026-11-20 | 1.14 | 506 | 48% | +15.5% | -1.2% | 12% | 2% | 127 / 177 | 16.3 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic ema20 1.8x | monthly EW | storm | +27.0% | -28.9% | 2026-11-20 | 1.15 | 506 | 48% | +15.7% | -1.0% | 12% | 2% | 128 / 177 | 16.4 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic ema20 1.5x | monthly EW | storm | +27.3% | -27.5% | 2026-11-20 | 1.17 | 507 | 48% | +15.8% | -0.8% | 12% | 2% | 127 / 176 | 16.3 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic ema20 1.8x, 1 close | monthly EW | storm | +27.0% | -28.8% | 2026-11-20 | 1.16 | 506 | 48% | +15.8% | -1.0% | 12% | 2% | 127 / 177 | 16.4 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic chandelier 3 ATR 1.8x | monthly EW | storm | +27.0% | -30.1% | 2026-11-20 | 1.15 | 506 | 47% | +15.7% | -1.4% | 13% | 2% | 128 / 177 | 16.4 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic chandelier 4 ATR 1.8x | monthly EW | storm | +27.0% | -30.1% | 2026-11-20 | 1.15 | 506 | 47% | +15.7% | -1.4% | 12% | 2% | 128 / 177 | 16.4 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic SAR 1.8x | monthly EW | storm | +26.9% | -28.8% | 2026-11-20 | 1.15 | 506 | 48% | +15.6% | -1.0% | 12% | 2% | 127 / 177 | 16.4 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: parabolic SAR 1.5x | monthly EW | storm | +26.9% | -27.4% | 2026-11-20 | 1.16 | 507 | 48% | +15.6% | -0.8% | 12% | 2% | 126 / 175 | 16.3 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; all names: parabolic ema20 1.8x | monthly EW | storm | +26.1% | -28.8% | 2026-11-20 | 1.14 | 513 | 48% | +13.0% | -1.3% | 12% | 2% | 119 / 169 | 15.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; all names: parabolic SAR 1.8x | monthly EW | storm | +26.2% | -27.3% | 2026-11-20 | 1.14 | 513 | 47% | +13.1% | -1.3% | 13% | 2% | 119 / 169 | 15.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + ema20 1.8x | monthly EW | storm | +29.6% | -32.5% | 2026-11-20 | 1.24 | 668 | 48% | +16.7% | -0.8% | 14% | 1% | 127 / 175 | 21.4 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x | monthly EW | storm | +29.7% | -32.0% | 2026-11-20 | 1.25 | 668 | 48% | +16.7% | -0.8% | 13% | 1% | 126 / 175 | 21.4 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + chandelier 3 ATR 1.8x | monthly EW | storm | +29.5% | -34.0% | 2026-11-20 | 1.24 | 668 | 48% | +16.6% | -1.1% | 14% | 1% | 127 / 176 | 21.4 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle only + ema20 1.8x | monthly EW | storm | +28.9% | -30.8% | 2026-11-20 | 1.23 | 650 | 48% | +16.4% | -1.2% | 13% | 1% | 127 / 175 | 20.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle only + SAR 1.8x | monthly EW | storm | +29.0% | -30.4% | 2026-11-20 | 1.23 | 650 | 48% | +16.4% | -1.2% | 13% | 1% | 126 / 175 | 20.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: turn add-on + ema20 1.8x | monthly EW | storm | +28.7% | -30.9% | 2026-11-20 | 1.21 | 554 | 49% | +16.5% | -0.5% | 13% | 2% | 128 / 179 | 18.1 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + ema20 1.8x | monthly EW | storm | +29.4% | -30.3% | 2026-11-20 | 1.25 | 663 | 49% | +15.9% | -0.4% | 13% | 1% | 119 / 167 | 20.2 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + all-names SAR 1.8x | monthly EW | storm | +29.3% | -31.4% | 2026-11-20 | 1.24 | 675 | 48% | +14.8% | -1.0% | 14% | 1% | 119 / 169 | 20.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + all-names ema20 1.8x | monthly EW | storm | +29.0% | -32.2% | 2026-11-20 | 1.23 | 675 | 48% | +14.7% | -1.0% | 14% | 1% | 120 / 169 | 20.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + SAR 1.8x | monthly EW | storm | +29.4% | -30.0% | 2026-11-20 | 1.25 | 663 | 49% | +15.9% | -0.4% | 12% | 1% | 119 / 167 | 20.2 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + all-names SAR 1.8x | monthly EW | storm | +29.0% | -29.4% | 2026-11-20 | 1.25 | 670 | 49% | +14.0% | -0.7% | 13% | 1% | 112 / 161 | 19.7 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 4 per industry | monthly EW | storm | +29.8% | -30.4% | 2026-11-20 | 1.26 | 590 | 47% | +16.9% | -1.6% | 13% | 1% | 126 / 175 | 18.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 3 per industry | monthly EW | storm | +28.0% | -31.3% | 2026-11-20 | 1.21 | 545 | 47% | +16.2% | -1.8% | 12% | 1% | 123 / 173 | 17.2 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + peak exit + SAR 1.8x + max 4 per industry | monthly EW | storm | +29.6% | -28.5% | 2026-11-20 | 1.27 | 598 | 48% | +16.0% | -1.2% | 12% | 1% | 117 / 166 | 18.2 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 2.0x | monthly EW | storm | +29.7% | -33.9% | 2026-11-20 | 1.24 | 668 | 48% | +16.8% | -0.9% | 14% | 1% | 128 / 176 | 21.5 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.5x | monthly EW | storm | +28.1% | -31.5% | 2026-11-20 | 1.22 | 678 | 48% | +15.0% | -0.7% | 13% | 1% | 119 / 167 | 20.7 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: turn add-on + SAR 1.8x | monthly EW | storm | +28.7% | -30.0% | 2026-11-20 | 1.21 | 554 | 49% | +16.4% | -0.5% | 12% | 2% | 128 / 179 | 18.1 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + all-names SAR 1.8x + max 4 per industry | monthly EW | storm | +29.3% | -30.0% | 2026-11-20 | 1.25 | 601 | 48% | +14.9% | -1.4% | 13% | 1% | 119 / 169 | 18.5 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 5 per industry | monthly EW | storm | +29.7% | -30.8% | 2026-11-20 | 1.25 | 621 | 48% | +16.9% | -1.4% | 14% | 1% | 126 / 175 | 19.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 6 per industry | monthly EW | storm | +29.4% | -31.3% | 2026-11-20 | 1.24 | 640 | 48% | +16.7% | -1.4% | 14% | 1% | 126 / 175 | 20.5 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 7 per industry | monthly EW | storm | +29.7% | -32.0% | 2026-11-20 | 1.25 | 650 | 48% | +16.8% | -1.2% | 14% | 1% | 126 / 175 | 20.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 25% of book per industry | monthly EW | storm | +29.8% | -31.9% | 2026-11-25 | 1.26 | 623 | 49% | +17.3% | -0.6% | 14% | 1% | 131 / 179 | 20.4 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 30% of book per industry | monthly EW | storm | +29.6% | -31.4% | 2026-11-20 | 1.25 | 639 | 49% | +16.9% | -0.8% | 14% | 1% | 128 / 178 | 20.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; cyclicals: upcycle add-on + SAR 1.8x + max 35% of book per industry | monthly EW | storm | +29.2% | -32.5% | 2026-11-20 | 1.23 | 654 | 48% | +16.5% | -0.8% | 13% | 1% | 128 / 176 | 21.1 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 4 per industry | monthly EW | storm | +27.4% | -28.9% | 2026-11-20 | 1.17 | 475 | 48% | +16.0% | -1.4% | 13% | 1% | 131 / 180 | 15.6 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; max 30% of book per industry | monthly EW | storm | +26.6% | -31.6% | 2026-11-20 | 1.14 | 491 | 47% | +15.3% | -1.3% | 12% | 2% | 128 / 178 | 15.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR 1.8x + cap max(4, 25%) | monthly EW | storm | +29.6% | -32.3% | 2026-11-20 | 1.25 | 636 | 49% | +17.3% | -0.5% | 14% | 1% | 132 / 179 | 20.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + trail -20% + cap max(4, 25%) | monthly EW | storm | +30.1% | -32.3% | 2026-11-20 | 1.26 | 636 | 49% | +17.3% | -0.5% | 14% | 1% | 132 / 179 | 20.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + trail -20% idio / -30% macro + cap max(4, 25%) | monthly EW | storm | +30.1% | -32.3% | 2026-11-20 | 1.26 | 636 | 49% | +17.3% | -0.5% | 14% | 1% | 132 / 179 | 20.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + 20% under a 45-day-old 90-day high + cap max(4, 25%) | monthly EW | storm | +30.4% | -33.8% | 2026-11-20 | 1.26 | 632 | 49% | +18.2% | -0.5% | 14% | 1% | 134 / 181 | 20.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR confirmed by 3 distribution days + cap max(4, 25%) | monthly EW | storm | +30.3% | -32.3% | 2026-11-20 | 1.27 | 636 | 49% | +17.5% | -0.5% | 14% | 1% | 130 / 179 | 20.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR confirmed by 2 distribution days + cap max(4, 25%) | monthly EW | storm | +30.3% | -31.0% | 2026-11-20 | 1.27 | 636 | 49% | +17.5% | -0.5% | 14% | 1% | 130 / 179 | 20.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + slow SAR (AF max 0.10) + cap max(4, 25%) | monthly EW | storm | +29.7% | -31.3% | 2026-11-20 | 1.25 | 636 | 49% | +17.3% | -0.5% | 14% | 1% | 132 / 179 | 20.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR, re-entry on a new high + cap max(4, 25%) | monthly EW | storm | +29.8% | -32.3% | 2026-11-20 | 1.25 | 639 | 49% | +17.2% | -0.6% | 14% | 1% | 130 / 178 | 20.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR 1.5x + cap max(4, 25%) | monthly EW | storm | +28.7% | -31.1% | 2026-11-20 | 1.24 | 651 | 49% | +15.7% | -0.4% | 13% | 1% | 123 / 170 | 20.3 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 2x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +28.4% | -30.7% | 2026-11-20 | 1.23 | 659 | 48% | +15.6% | -0.8% | 14% | 1% | 123 / 169 | 20.4 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 2.5x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +29.6% | -30.7% | 2026-11-20 | 1.26 | 646 | 49% | +16.7% | -0.5% | 14% | 1% | 128 / 175 | 20.7 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 3x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +30.3% | -32.2% | 2026-11-20 | 1.27 | 640 | 49% | +17.6% | -0.5% | 14% | 1% | 130 / 178 | 20.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 4x in 6 months, re-entry + cap max(4, 25%) | monthly EW | storm | +30.2% | -35.1% | 2026-11-20 | 1.26 | 637 | 49% | +17.5% | -0.6% | 14% | 1% | 132 / 179 | 20.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 3x in 12 months, re-entry + cap max(4, 25%) | monthly EW | storm | +28.3% | -30.1% | 2026-11-20 | 1.22 | 659 | 48% | +15.6% | -0.8% | 12% | 1% | 126 / 170 | 20.5 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at 1.6x in 3 months, re-entry + cap max(4, 25%) | monthly EW | storm | +28.7% | -30.5% | 2026-11-20 | 1.23 | 656 | 50% | +15.1% | -0.2% | 12% | 1% | 119 / 167 | 20.0 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +29.8% | -32.3% | 2026-11-20 | 1.25 | 639 | 49% | +17.2% | -0.6% | 14% | 1% | 130 / 178 | 20.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + slow SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +29.9% | -31.3% | 2026-11-20 | 1.26 | 639 | 49% | +17.3% | -0.6% | 14% | 1% | 130 / 178 | 20.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 15%) + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +29.1% | -32.3% | 2026-11-20 | 1.23 | 662 | 49% | +17.3% | -0.8% | 14% | 1% | 130 / 179 | 21.7 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 10%) + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +29.1% | -32.3% | 2026-11-20 | 1.23 | 665 | 49% | +17.3% | -0.8% | 14% | 1% | 130 / 179 | 21.8 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no proven bar) + SAR 1.8x150d, re-entry + cap max(4, 25%) | monthly EW | storm | +29.1% | -32.3% | 2026-11-20 | 1.23 | 678 | 48% | +17.2% | -1.2% | 14% | 1% | 128 / 177 | 21.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 15%) + slow SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +29.3% | -31.3% | 2026-11-20 | 1.24 | 662 | 49% | +17.4% | -0.8% | 14% | 1% | 130 / 179 | 21.7 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (proven 15%) + trail -20% idio / -30% macro, re-entry + cap max(4, 25%) | monthly EW | storm | +29.5% | -32.3% | 2026-11-20 | 1.24 | 660 | 49% | +17.4% | -0.7% | 14% | 1% | 132 / 180 | 21.7 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no peak block) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +29.7% | -32.3% | 2026-11-20 | 1.25 | 646 | 49% | +17.0% | -0.8% | 14% | 1% | 128 / 177 | 20.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no peak block, proven 15%) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +29.2% | -32.3% | 2026-11-20 | 1.24 | 672 | 49% | +17.2% | -0.9% | 14% | 1% | 128 / 179 | 22.0 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, 6+ quarters, no bars) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +29.4% | -32.3% | 2026-11-20 | 1.24 | 692 | 48% | +17.1% | -1.3% | 14% | 2% | 126 / 176 | 22.3 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + SAR, re-entry + cap max(4, 25%) | monthly EW | storm | +29.3% | -32.3% | 2026-11-20 | 1.24 | 675 | 49% | +17.3% | -0.8% | 14% | 1% | 128 / 178 | 22.0 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + SAR confirmed by 2 distribution days, re-entry + cap max(4, 25%) | monthly EW | storm | +29.7% | -32.7% | 2026-11-20 | 1.24 | 675 | 49% | +17.5% | -0.8% | 15% | 1% | 128 / 178 | 22.0 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (no peak block, proven 15%) + SAR confirmed by 2 distribution days, re-entry + cap max(4, 25%) | monthly EW | storm | +29.4% | -32.1% | 2026-11-20 | 1.24 | 672 | 49% | +17.3% | -0.9% | 14% | 1% | 128 / 179 | 22.0 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + PCB (brand 4x/6m near 3y high) + cap max(4, 25%) | monthly EW | storm | +30.3% | -34.3% | 2026-11-20 | 1.26 | 633 | 49% | +18.2% | -0.6% | 14% | 1% | 134 / 181 | 20.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB + cap max(4, 25%) | monthly EW | storm | +30.5% | -35.0% | 2026-11-20 | 1.26 | 668 | 49% | +19.5% | -0.9% | 14% | 1% | 134 / 182 | 22.2 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + PCB stop armed at 1.8x150d + cap max(4, 25%) | monthly EW | storm | +30.3% | -32.4% | 2026-11-20 | 1.27 | 630 | 49% | +18.4% | -0.3% | 13% | 1% | 134 / 181 | 20.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + PCB stop armed at 3x/6m + cap max(4, 25%) | monthly EW | storm | +30.1% | -33.5% | 2026-11-20 | 1.26 | 631 | 49% | +17.6% | -0.3% | 14% | 1% | 134 / 181 | 20.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle + SAR armed at the PCB brand + cap max(4, 25%) | monthly EW | storm | +30.3% | -33.9% | 2026-11-20 | 1.26 | 635 | 49% | +17.5% | -0.6% | 14% | 1% | 133 / 180 | 20.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB stop armed at 1.8x150d + cap max(4, 25%) | monthly EW | storm | +30.3% | -33.6% | 2026-11-20 | 1.25 | 666 | 49% | +19.1% | -0.7% | 14% | 2% | 133 / 181 | 22.1 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB without the market-shock excuse + cap max(4, 25%) | monthly EW | storm | +29.9% | -34.5% | 2026-11-20 | 1.24 | 667 | 49% | +18.3% | -0.8% | 14% | 1% | 133 / 181 | 22.1 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB, floor 25% under the high + cap max(4, 25%) | monthly EW | storm | +29.9% | -35.0% | 2026-11-20 | 1.24 | 667 | 49% | +18.4% | -0.8% | 14% | 1% | 133 / 182 | 22.2 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB, fast speed 0.15 once doubled + cap max(4, 25%) | monthly EW | storm | +30.6% | -34.2% | 2026-11-20 | 1.26 | 668 | 49% | +19.3% | -0.9% | 14% | 1% | 133 / 182 | 22.2 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + PCB armed at 3x/6m near 3y high + cap max(4, 25%) | monthly EW | storm | +30.1% | -34.4% | 2026-11-20 | 1.25 | 666 | 49% | +18.4% | -0.6% | 14% | 2% | 134 / 181 | 22.1 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit; lane: upcycle (bare read, proven 15% or unknown) + SAR 1.8x150d, re-entry + cap max(4, 25%) [ref] | monthly EW | storm | +29.3% | -32.3% | 2026-11-20 | 1.24 | 675 | 49% | +17.3% | -0.8% | 14% | 1% | 128 / 178 | 22.0 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -10/-15 | +20.8% | -27.3% | 2026-11-05 | 1.01 | 505 | 48% | +15.5% | -1.2% | 12% | 2% | 129 / 178 | 16.5 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + NDX ladder -12/-20 | +23.0% | -28.9% | 2026-11-20 | 1.07 | 505 | 48% | +15.5% | -1.2% | 12% | 2% | 129 / 178 | 16.5 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | NDX ladder -10/-15 alone | +21.1% | -27.3% | 2026-11-05 | 1.02 | 505 | 48% | +15.5% | -1.2% | 12% | 2% | 129 / 178 | 16.5 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + book ladder -15/-20 | +21.6% | -24.7% | 2026-03-26 | 1.05 | 505 | 48% | +15.5% | -1.2% | 12% | 2% | 129 / 178 | 16.5 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x all | +33.7% | -33.2% | 2023-05-02 | 1.21 | 505 | 48% | +15.5% | -1.2% | 12% | 2% | 129 / 178 | 16.5 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top quintile | +28.2% | -31.7% | 2023-05-02 | 1.13 | 505 | 48% | +15.5% | -1.2% | 12% | 2% | 129 / 178 | 16.5 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, V-shape 2x quality top decile | +27.7% | -30.2% | 2026-11-20 | 1.14 | 505 | 48% | +15.5% | -1.2% | 12% | 2% | 129 / 178 | 16.5 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 1x all | +25.0% | -30.2% | 2026-11-20 | 1.09 | 578 | 48% | +14.8% | -1.4% | 12% | 2% | 120 / 168 | 17.3 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile | +26.2% | -30.2% | 2026-11-20 | 1.12 | 578 | 48% | +14.8% | -1.4% | 12% | 2% | 120 / 168 | 17.3 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all | +28.7% | -33.7% | 2020-04-03 | 1.15 | 578 | 48% | +14.8% | -1.4% | 12% | 2% | 120 / 168 | 17.3 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile | +27.3% | -30.2% | 2026-11-20 | 1.15 | 578 | 48% | +14.8% | -1.4% | 12% | 2% | 120 / 168 | 17.3 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest | +29.9% | -33.9% | 2020-04-03 | 1.17 | 578 | 48% | +14.8% | -1.4% | 12% | 2% | 120 / 168 | 17.3 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all | +29.5% | -34.7% | 2020-04-03 | 1.16 | 578 | 48% | +14.8% | -1.4% | 12% | 2% | 120 / 168 | 17.3 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x top-quartile, index exit | +27.0% | -30.2% | 2026-11-20 | 1.14 | 590 | 48% | +14.4% | -0.8% | 11% | 2% | 106 / 158 | 16.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 2x all, index exit | +29.6% | -33.5% | 2020-04-03 | 1.19 | 590 | 48% | +14.4% | -0.8% | 11% | 2% | 106 / 158 | 16.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +30.4% | -33.7% | 2020-04-03 | 1.19 | 590 | 48% | +14.4% | -0.8% | 11% | 2% | 106 / 158 | 16.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + V stop-sized all, index exit | +30.4% | -34.5% | 2020-04-03 | 1.20 | 590 | 48% | +14.4% | -0.8% | 11% | 2% | 106 / 158 | 16.9 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + stock V 2x in bear recoveries | +26.8% | -30.2% | 2026-11-20 | 1.12 | 518 | 47% | +15.1% | -1.6% | 12% | 2% | 132 / 180 | 16.7 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +33.2% | -30.2% | 2026-11-20 | 1.24 | 518 | 47% | +15.1% | -1.6% | 12% | 2% | 132 / 180 | 16.7 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in V windows | +33.4% | -30.2% | 2026-11-20 | 1.27 | 505 | 48% | +15.5% | -1.2% | 12% | 2% | 129 / 178 | 16.5 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries | +27.2% | -33.2% | 2023-05-02 | 1.08 | 505 | 48% | +15.5% | -1.2% | 12% | 2% | 129 / 178 | 16.5 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak | +29.1% | -33.2% | 2023-05-02 | 1.13 | 505 | 48% | +15.5% | -1.2% | 12% | 2% | 129 / 178 | 16.5 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until below 50-day | +26.8% | -32.1% | 2023-02-22 | 1.13 | 505 | 48% | +15.5% | -1.2% | 12% | 2% | 129 / 178 | 16.5 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +27.2% | -33.2% | 2023-05-02 | 1.08 | 505 | 48% | +15.5% | -1.2% | 12% | 2% | 129 / 178 | 16.5 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +28.9% | -33.2% | 2023-05-02 | 1.13 | 505 | 48% | +15.5% | -1.2% | 12% | 2% | 129 / 178 | 16.5 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm + 2x fresh confirmations in bear recoveries | +28.0% | -31.0% | 2023-10-26 | 1.12 | 505 | 48% | +15.5% | -1.2% | 12% | 2% | 129 / 178 | 16.5 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +34.4% | -31.0% | 2023-10-26 | 1.24 | 505 | 48% | +15.5% | -1.2% | 12% | 2% | 129 / 178 | 16.5 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +36.3% | -32.4% | 2023-10-26 | 1.29 | 505 | 48% | +15.5% | -1.2% | 12% | 2% | 129 / 178 | 16.5 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +33.6% | -30.2% | 2026-11-20 | 1.28 | 505 | 48% | +15.5% | -1.2% | 12% | 2% | 129 / 178 | 16.5 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +34.4% | -31.0% | 2023-10-26 | 1.24 | 505 | 48% | +15.5% | -1.2% | 12% | 2% | 129 / 178 | 16.5 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +36.2% | -31.0% | 2023-10-26 | 1.28 | 505 | 48% | +15.5% | -1.2% | 12% | 2% | 129 / 178 | 16.5 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | drift | storm | +26.3% | -34.0% | 2026-11-20 | 1.10 | 608 | 47% | +14.3% | -1.6% | 12% | 2% | 130 / 177 | 19.7 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm | +25.4% | -32.1% | 2026-11-20 | 1.10 | 608 | 47% | +14.3% | -1.6% | 12% | 2% | 130 / 177 | 19.7 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit or TCB L3 | monthly EW | storm | +24.3% | -30.9% | 2026-11-23 | 1.07 | 612 | 47% | +12.8% | -1.6% | 11% | 1% | 120 / 165 | 18.5 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | none | +26.8% | -34.5% | 2018-12-24 | 1.07 | 608 | 47% | +14.3% | -1.6% | 12% | 2% | 130 / 177 | 19.7 | 31 |
| G15.Q75.G67 | daily, 5-day confirmation, list join | Caution/Exit | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +33.3% | -32.1% | 2026-11-20 | 1.23 | 608 | 47% | +14.3% | -1.6% | 12% | 2% | 130 / 177 | 19.7 | 31 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | drift | storm | +25.1% | -34.0% | 2026-11-20 | 1.02 | 490 | 45% | +11.8% | -2.3% | 10% | 1% | 118 / 160 | 14.4 | 31 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit | monthly EW | storm | +24.1% | -31.6% | 2026-11-20 | 1.01 | 490 | 45% | +11.8% | -2.3% | 10% | 1% | 118 / 160 | 14.4 | 31 |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | Caution/Exit or TCB L3 | monthly EW | storm | +25.7% | -29.3% | 2026-11-23 | 1.06 | 462 | 48% | +12.0% | -0.9% | 11% | 0% | 118 / 160 | 13.5 | 31 |
| G15.Q75.G67 | month-end | Caution/Exit | drift | storm | +26.7% | -30.1% | 2025-04-07 | 1.11 | 542 | 48% | +16.8% | -0.7% | 13% | 2% | 152 / 196 | 19.4 | 31 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm | +25.5% | -28.5% | 2025-04-07 | 1.10 | 542 | 48% | +16.8% | -0.7% | 13% | 2% | 152 / 196 | 19.4 | 31 |
| G15.Q75.G67 | month-end | Caution/Exit or TCB L3 | monthly EW | storm | +25.3% | -29.4% | 2018-12-24 | 1.08 | 548 | 48% | +15.2% | -0.7% | 13% | 1% | 123 / 182 | 18.2 | 31 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend half | +22.1% | -28.7% | 2018-12-24 | 1.05 | 542 | 48% | +16.8% | -0.7% | 13% | 2% | 152 / 196 | 19.4 | 31 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | storm + trend out | +18.5% | -35.4% | 2019-10-02 | 0.94 | 542 | 48% | +16.8% | -0.7% | 13% | 2% | 152 / 196 | 19.4 | 31 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | trend half | +22.9% | -29.8% | 2018-12-24 | 1.06 | 542 | 48% | +16.8% | -0.7% | 13% | 2% | 152 / 196 | 19.4 | 31 |
| G15.Q75.G67 | month-end | Caution/Exit | monthly EW | none | +26.9% | -35.1% | 2020-03-18 | 1.07 | 542 | 48% | +16.8% | -0.7% | 13% | 2% | 152 / 196 | 19.4 | 31 |
| S&P 500 | | | | | +12.3% | -33.9% | 2020-03-23 | 0.78 | | | | | | | | | |

**Calendar years (daily, 5-day confirmation; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | S&P 500 |
|---|---:|---:|
| 2011 | +0.0% | -0.4% |
| 2012 | +16.2% | +13.4% |
| 2013 | +56.7% | +29.6% |
| 2014 | +18.9% | +11.4% |
| 2015 | +19.7% | -0.7% |
| 2016 | +9.0% | +9.5% |
| 2017 | +62.0% | +19.4% |
| 2018 | +17.7% | -6.2% |
| 2019 | +40.1% | +28.9% |
| 2020 | +101.8% | +16.3% |
| 2021 | +31.6% | +26.9% |
| 2022 | -15.1% | -19.4% |
| 2023 | +33.6% | +24.2% |
| 2024 | +26.6% | +23.3% |
| 2025 | +20.6% | +16.4% |
| 2026 | +4.1% | +5.6% |

**Calendar years (month-end; weights monthly EW; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | S&P 500 |
|---|---:|---:|
| 2011 | +0.0% | -0.4% |
| 2012 | +9.4% | +13.4% |
| 2013 | +52.1% | +29.6% |
| 2014 | +19.8% | +11.4% |
| 2015 | +18.0% | -0.7% |
| 2016 | +8.0% | +9.5% |
| 2017 | +49.9% | +19.4% |
| 2018 | +11.8% | -6.2% |
| 2019 | +40.5% | +28.9% |
| 2020 | +88.1% | +16.3% |
| 2021 | +27.0% | +26.9% |
| 2022 | -15.5% | -19.4% |
| 2023 | +35.4% | +24.2% |
| 2024 | +45.5% | +23.3% |
| 2025 | +17.9% | +16.4% |
| 2026 | +6.9% | +5.6% |

**Calendar years (daily, 5-day confirmation; weights drift; exit on Caution/Exit; storm breaker):**

| Year | G15.Q75.G67 | S&P 500 |
|---|---:|---:|
| 2011 | +0.0% | -0.4% |
| 2012 | +16.0% | +13.4% |
| 2013 | +57.1% | +29.6% |
| 2014 | +24.2% | +11.4% |
| 2015 | +21.2% | -0.7% |
| 2016 | +6.7% | +9.5% |
| 2017 | +64.3% | +19.4% |
| 2018 | +18.0% | -6.2% |
| 2019 | +39.0% | +28.9% |
| 2020 | +109.1% | +16.3% |
| 2021 | +32.4% | +26.9% |
| 2022 | -15.7% | -19.4% |
| 2023 | +32.7% | +24.2% |
| 2024 | +25.8% | +23.3% |
| 2025 | +20.1% | +16.4% |
| 2026 | +7.3% | +5.6% |

**12 months after each crash trough** (crash = NASDAQ-100 close 18%+ below its 2-year high; trough = the low; the portfolio's return over the next 365 calendar days, exit on Caution/Exit, breaker on):

| Rule | Cadence | Weights held | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) | Average |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| G15.Q75.G67 | daily | drift | storm | +51.1% | +116.4% | +28.7% | +52.6% |  | +62.2% |
| G15.Q75.G67 | daily | monthly EW | storm | +53.1% | +113.3% | +30.2% | +49.1% |  | +61.4% |
| G15.Q75.G67 | daily, 3-day confirmation | drift | storm | +48.7% | +133.5% | +35.2% | +54.9% |  | +68.1% |
| G15.Q75.G67 | daily, 3-day confirmation | monthly EW | storm | +49.8% | +127.8% | +34.5% | +50.9% |  | +65.8% |
| G15.Q75.G67 | daily, 5-day confirmation | drift | storm | +50.1% | +134.8% | +33.8% | +47.9% |  | +66.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm | +51.2% | +127.7% | +34.7% | +44.0% |  | +64.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G30.Q75 | +60.9% | +129.1% | +32.9% | +47.1% |  | +67.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, sticky re-entry G40.Q75 | +60.3% | +126.1% | +32.9% | +45.6% |  | +66.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core relative strength + 2 of 3 | +58.1% | +113.8% | +31.1% | +37.2% |  | +60.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers (no margin) | +54.5% | +125.0% | +32.0% | +42.1% |  | +63.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8 by RS | +55.1% | +122.3% | +29.9% | +43.6% |  | +62.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + growth vs peers, top 8, stop -40% | +55.4% | +122.3% | +27.6% | +42.1% |  | +61.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, franchise core RS + 2 of 3, top 8, stop -40% | +51.0% | +118.9% | +30.8% | +39.1% |  | +59.9% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend half | +33.1% | +93.4% | +30.8% | +30.1% |  | +46.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + trend out | +16.7% | +63.3% | +26.9% | +16.9% |  | +31.0% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | trend half | +37.3% | +102.5% | +29.3% | +34.2% |  | +50.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | none | +60.6% | +149.0% | +40.4% | +52.9% |  | +75.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -10/-15 | +22.0% | +70.6% | +28.9% | +21.6% |  | +35.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + NDX ladder -12/-20 | +29.3% | +90.7% | +35.3% | +18.8% |  | +43.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | NDX ladder -10/-15 alone | +22.0% | +63.5% | +28.0% | +21.6% |  | +33.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + book ladder -15/-20 | +20.2% | +93.2% | +28.2% | +11.5% |  | +38.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x all | +82.8% | +218.4% | +38.6% | +78.2% |  | +104.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top quintile | +60.8% | +142.7% | +22.2% | +60.3% |  | +71.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, V-shape 2x quality top decile | +62.6% | +134.0% | +30.4% | +46.1% |  | +68.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 1x all | +46.0% | +96.3% | +34.7% | +35.5% |  | +53.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile | +48.4% | +116.5% | +34.7% | +39.3% |  | +59.7% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all | +61.6% | +132.4% | +34.7% | +55.8% |  | +71.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile | +50.9% | +137.5% | +34.7% | +42.9% |  | +66.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest | +64.2% | +154.4% | +34.7% | +59.7% |  | +78.2% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all | +65.4% | +138.4% | +34.7% | +61.8% |  | +75.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x top-quartile, index exit | +69.7% | +117.3% | +34.7% | +34.7% |  | +64.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 2x all, index exit | +97.4% | +131.7% | +34.7% | +47.3% |  | +77.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V 3x top-quartile, 2x rest, index exit | +100.2% | +150.7% | +34.7% | +46.7% |  | +83.1% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + V stop-sized all, index exit | +101.2% | +139.6% | +34.7% | +53.5% |  | +82.3% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + stock V 2x in bear recoveries | +51.2% | +127.7% | +31.0% | +44.0% |  | +63.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + stock V 2x in bear recoveries | +82.8% | +218.4% | +31.0% | +78.2% |  | +102.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in V windows | +82.8% | +218.4% | +34.7% | +78.2% |  | +103.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries | +51.2% | +127.7% | +38.6% | +44.0% |  | +65.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak | +51.2% | +127.7% | +71.4% | +44.0% |  | +73.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until below 50-day | +51.2% | +127.7% | +31.5% | +44.0% |  | +63.6% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break | +51.2% | +127.7% | +38.6% | +44.0% |  | +65.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm, 2x in bear recoveries until peak or 150-day break, re-armed | +51.2% | +127.7% | +68.2% | +44.0% |  | +72.8% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm + 2x fresh confirmations in bear recoveries | +51.2% | +127.7% | +50.7% | +44.0% |  | +68.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries | +82.8% | +218.4% | +50.7% | +78.2% |  | +107.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | +82.8% | +218.4% | +86.4% | +78.2% |  | +116.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | +82.8% | +218.4% | +38.2% | +78.2% |  | +104.4% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | +82.8% | +218.4% | +50.7% | +78.2% |  | +107.5% |
| G15.Q75.G67 | daily, 5-day confirmation | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +82.8% | +218.4% | +82.9% | +78.2% |  | +115.6% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | drift | storm | +44.3% | +132.8% | +34.3% | +48.7% |  | +65.0% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm | +45.1% | +126.7% | +35.9% | +45.7% |  | +63.4% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | none | +54.1% | +148.7% | +41.3% | +54.7% |  | +74.7% |
| G15.Q75.G67 | daily, 5-day confirmation, list join | monthly EW | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | +73.0% | +215.5% | +64.6% | +81.0% |  | +108.6% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | drift | storm | +38.0% | +120.1% | +33.0% | +45.3% |  | +59.1% |
| G15.Q75.G67 | daily, Breakout/Pullback/Ignition events only | monthly EW | storm | +38.3% | +115.8% | +33.8% | +42.2% |  | +57.5% |
| G15.Q75.G67 | month-end | drift | storm | +49.4% | +123.0% | +35.8% | +54.5% |  | +65.7% |
| G15.Q75.G67 | month-end | monthly EW | storm | +49.8% | +114.7% | +36.4% | +50.4% |  | +62.8% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend half | +29.8% | +84.5% | +31.3% | +34.6% |  | +45.1% |
| G15.Q75.G67 | month-end | monthly EW | storm + trend out | +12.1% | +57.9% | +26.2% | +19.8% |  | +29.0% |
| G15.Q75.G67 | month-end | monthly EW | trend half | +33.3% | +96.1% | +34.7% | +39.1% |  | +50.8% |
| G15.Q75.G67 | month-end | monthly EW | none | +57.6% | +141.2% | +43.8% | +60.3% |  | +75.7% |

**Portfolio fall inside each crash window** (peak-to-trough of the portfolio between the NASDAQ-100 peak and trough; 5-day confirmation, month-end equal weight, exit on Caution/Exit):

| Rule | Breaker | 2018-08-29 → 2018-12-24 (-23%) | 2020-02-19 → 2020-03-20 (-28%) | 2021-11-19 → 2022-12-28 (-36%) | 2025-02-19 → 2025-04-08 (-23%) | 2026-10-06 → 2026-11-20 (-20%) |
|---|---|---:|---:|---:|---:|---:|
| G15.Q75.G67 | storm | -25.4% | -24.6% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm, sticky re-entry G30.Q75 | -27.1% | -24.3% | -23.3% | -24.1% | -24.8% |
| G15.Q75.G67 | storm, sticky re-entry G40.Q75 | -27.1% | -24.3% | -23.3% | -24.1% | -24.8% |
| G15.Q75.G67 | storm, franchise core relative strength + 2 of 3 | -22.9% | -24.4% | -25.8% | -25.8% | -30.4% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers (no margin) | -24.5% | -24.8% | -27.4% | -25.4% | -28.8% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8 by RS | -27.2% | -24.4% | -25.9% | -23.6% | -32.9% |
| G15.Q75.G67 | storm, franchise core RS + growth vs peers, top 8, stop -40% | -26.9% | -24.4% | -24.7% | -23.4% | -29.2% |
| G15.Q75.G67 | storm, franchise core RS + 2 of 3, top 8, stop -40% | -26.6% | -24.1% | -24.7% | -24.8% | -29.2% |
| G15.Q75.G67 | storm + trend half | -26.4% | -20.2% | -23.0% | -22.1% | -25.5% |
| G15.Q75.G67 | storm + trend out | -28.1% | -15.9% | -23.0% | -19.9% | -25.5% |
| G15.Q75.G67 | trend half | -28.4% | -25.4% | -28.0% | -23.0% | -25.5% |
| G15.Q75.G67 | none | -29.3% | -34.6% | -35.2% | -26.3% | -27.9% |
| G15.Q75.G67 | storm + NDX ladder -10/-15 | -19.5% | -16.0% | -22.0% | -18.4% | -21.4% |
| G15.Q75.G67 | storm + NDX ladder -12/-20 | -20.4% | -18.2% | -23.0% | -20.4% | -26.6% |
| G15.Q75.G67 | NDX ladder -10/-15 alone | -19.5% | -16.0% | -26.1% | -18.4% | -21.4% |
| G15.Q75.G67 | storm + book ladder -15/-20 | -22.7% | -20.3% | -18.6% | -20.4% | -15.2% |
| G15.Q75.G67 | storm, V-shape 2x all | -25.4% | -24.6% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm, V-shape 2x quality top quintile | -25.4% | -24.6% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm, V-shape 2x quality top decile | -25.4% | -24.6% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm + V 1x all | -25.4% | -24.6% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm + V 2x top-quartile | -25.4% | -24.6% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm + V 2x all | -25.4% | -24.6% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm + V 3x top-quartile | -25.4% | -24.6% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest | -25.4% | -24.6% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm + V stop-sized all | -25.4% | -24.6% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm + V 2x top-quartile, index exit | -25.4% | -24.6% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm + V 2x all, index exit | -25.4% | -24.6% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm + V 3x top-quartile, 2x rest, index exit | -25.4% | -24.6% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm + V stop-sized all, index exit | -25.4% | -24.6% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm + stock V 2x in bear recoveries | -25.4% | -24.6% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm 2x V windows + stock V 2x in bear recoveries | -25.4% | -24.6% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm, 2x in V windows | -25.4% | -24.6% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm, 2x in bear recoveries | -25.4% | -24.6% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak | -25.4% | -24.6% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm, 2x in bear recoveries until below 50-day | -25.4% | -24.6% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break | -25.4% | -24.6% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm, 2x in bear recoveries until peak or 150-day break, re-armed | -25.4% | -24.6% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm + 2x fresh confirmations in bear recoveries | -25.4% | -24.6% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries | -25.4% | -24.6% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak | -25.4% | -24.6% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until below 50-day | -25.4% | -24.6% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break | -25.4% | -24.6% | -23.0% | -24.4% | -27.9% |
| G15.Q75.G67 | storm 2x V windows + 2x fresh confirmations in bear recoveries until peak or 150-day break, re-armed | -25.4% | -24.6% | -23.0% | -24.4% | -27.9% |
| exposure: storm (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| exposure: storm + trend half (mean in window) | | 0.73 | 0.49 | 0.15 | 0.69 | 0.93 |
| exposure: trend half (mean in window) | | 0.73 | 0.67 | 0.62 | 0.71 | 0.94 |
| exposure: storm + NDX ladder -10/-15 (mean in window) | | 0.70 | 0.41 | 0.15 | 0.63 | 0.75 |
| exposure: storm + NDX ladder -12/-20 (mean in window) | | 0.74 | 0.45 | 0.15 | 0.64 | 0.82 |
| exposure: storm, V-shape 2x all (mean in window) | | 0.98 | 0.63 | 0.15 | 0.96 | 0.99 |
| S&P 500 | | -19.8% | -31.9% | -25.4% | -18.9% | -11.6% |
| S&P 500 | | | | +37.1% | +69.8% | +26.4% | +36.1% |  | +42.4% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 34; median capture 37%, median share of time held 43%, median round trips 5, median re-buy price vs the previous exit +24.3% (100% of re-entries above the exit price), median worst stock drawdown in the span -50% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 4 | 22% | +2777% | -3% | -1% | -66% | -15% | +13% | +239% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 14 | 35% | +2351% | +16% | 5% | -69% | -27% | +37% | +14% |
| AXON | 2015-01-05 → 2025-03-05 | 10.2 | 8 | 29% | +1982% | +43% | 12% | -59% | -18% | +45% | +18% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 52% | +1578% | +182% | 37% | -51% | -14% | +104% | +19% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| HEI | 2012-12-12 → 2024-12-24 | 12.0 | 3 | 10% | +1370% | +15% | 5% | -58% | -9% | +23% | +341% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 50% | +1331% | +50% | 15% | -48% | -14% | +46% | +50% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| SHOP.TO | 2017-11-15 → 2026-01-26 | 8.2 | 8 | 39% | +1291% | +122% | 30% | -85% | -23% | +137% | +24% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 7 | 40% | +1234% | +116% | 30% | -34% | -13% | +97% | +16% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 8 | 58% | +1209% | +328% | 57% | -47% | -10% | +77% | +17% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 48% | +1178% | +180% | 40% | -48% | -23% | +105% | +27% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 3 | 13% | +1130% | -9% | -4% | -56% | -13% | +7% | +269% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 12 | 43% | +986% | +60% | 20% | -51% | -19% | +83% | +17% |
| FIX | 2023-06-15 → 2026-08-07 | 3.1 | 3 | 85% | +953% | +526% | 78% | -46% | -5% | +240% | +30% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 54% | +856% | +84% | 27% | -37% | -21% | +43% | +30% |
| NVMI.TA | 2016-05-11 → 2022-03-02 | 5.8 | 2 | 35% | +845% | +98% | 30% | -35% | -17% | +138% | +377% |
| URI | 2012-12-24 → 2023-10-25 | 10.8 | 4 | 17% | +797% | +50% | 19% | -64% | -9% | +55% | +15% |
| SE | 2019-08-28 → 2021-11-30 | 2.3 | 3 | 89% | +792% | +434% | 77% | -29% | -14% | +483% | +29% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |
| GMAB.CO | 2014-12-02 → 2023-02-16 | 8.2 | 6 | 43% | +694% | +149% | 44% | -48% | -21% | +98% | +17% |
| MPWR | 2015-11-03 → 2023-09-15 | 7.9 | 4 | 39% | +692% | +42% | 17% | -46% | -19% | +78% | +29% |
| GOOG | 2012-09-05 → 2022-01-20 | 9.4 | 6 | 58% | +687% | +157% | 46% | -31% | -15% | +79% | +18% |
| GOOGL | 2012-09-05 → 2022-01-24 | 9.4 | 6 | 52% | +668% | +112% | 37% | -31% | -15% | +74% | +19% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, sticky re-entry G30.Q75.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 38; median capture 39%, median share of time held 47%, median round trips 7, median re-buy price vs the previous exit +20.9% (100% of re-entries above the exit price), median worst stock drawdown in the span -51% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 46% | +4069% | +369% | 41% | -52% | -27% | +224% | +25% |
| SMCI | 2014-06-11 → 2024-04-25 | 9.9 | 3 | 20% | +3376% | +806% | 62% | -72% | +36% | +159% | +114% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 4 | 22% | +3131% | +10% | 3% | -48% | -16% | +67% | +34% |
| PANW | 2014-02-07 → 2026-11-12 | 12.8 | 12 | 47% | +2844% | +98% | 20% | -48% | -23% | +105% | +25% |
| NVDA | 2018-05-09 → 2026-11-05 | 8.5 | 4 | 22% | +2777% | -3% | -1% | -66% | -15% | +13% | +239% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 16 | 44% | +2351% | +65% | 16% | -69% | -27% | +75% | +14% |
| MPWR | 2015-11-03 → 2026-07-22 | 10.7 | 9 | 63% | +2341% | +432% | 52% | -52% | -19% | +122% | +21% |
| AXON | 2015-01-05 → 2025-03-05 | 10.2 | 8 | 31% | +1982% | +75% | 19% | -59% | -18% | +45% | +15% |
| HEI | 2012-12-12 → 2026-12-31 | 14.1 | 10 | 46% | +1952% | +294% | 45% | -58% | -14% | +147% | +15% |
| TSLA | 2014-10-24 → 2022-02-02 | 7.3 | 4 | 18% | +1825% | +286% | 46% | -61% | -5% | +322% | +54% |
| SHOP.TO | 2017-11-15 → 2026-12-31 | 9.1 | 9 | 37% | +1638% | +165% | 34% | -85% | -23% | +137% | +21% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +90% | 23% | -77% | -20% | +71% | +23% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 52% | +1578% | +182% | 37% | -51% | -14% | +104% | +19% |
| ASML.AS | 2012-02-14 → 2024-07-30 | 12.5 | 6 | 30% | +1577% | +60% | 17% | -56% | -13% | +81% | +35% |
| XYZ | 2016-12-13 → 2021-03-29 | 4.3 | 4 | 67% | +1372% | +504% | 67% | -62% | -45% | +373% | +13% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 5 | 69% | +1331% | +361% | 57% | -48% | -14% | +207% | +32% |
| URI | 2012-12-24 → 2024-06-17 | 11.5 | 5 | 21% | +1303% | +100% | 26% | -64% | -9% | +55% | +16% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 37% | +1303% | +245% | 47% | -58% | -16% | +88% | +12% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 8 | 44% | +1234% | +96% | 26% | -34% | -13% | +97% | +16% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 8 | 58% | +1209% | +328% | 57% | -47% | -10% | +77% | +17% |
| TDG | 2012-01-12 → 2021-08-18 | 9.6 | 5 | 69% | +1091% | +313% | 57% | -63% | -5% | +215% | +25% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 45% | +986% | +38% | 13% | -51% | -19% | +83% | +20% |
| UTHR | 2012-07-25 → 2026-07-01 | 13.9 | 6 | 26% | +986% | +168% | 41% | -60% | -8% | +59% | +31% |
| FIX | 2023-06-15 → 2026-08-07 | 3.1 | 3 | 89% | +953% | +586% | 82% | -46% | -5% | +240% | +24% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 6 | 57% | +931% | +280% | 57% | -68% | -10% | +68% | +31% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 54% | +856% | +84% | 27% | -37% | -21% | +43% | +30% |
| NVMI.TA | 2016-05-11 → 2022-03-02 | 5.8 | 6 | 73% | +845% | +257% | 57% | -35% | -8% | +138% | +8% |
| BKNG | 2012-02-24 → 2025-10-02 | 13.6 | 11 | 37% | +832% | +45% | 17% | -48% | -14% | +45% | +19% |
| APO | 2013-06-21 → 2024-08-08 | 11.1 | 4 | 26% | +819% | +107% | 33% | -57% | -6% | +44% | +25% |
| SE | 2019-08-28 → 2021-11-30 | 2.3 | 3 | 89% | +792% | +434% | 77% | -29% | -14% | +483% | +29% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core relative strength + 2 of 3.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 46; median capture 40%, median share of time held 57%, median round trips 3, median re-buy price vs the previous exit +60.7% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 3 | 61% | +4069% | +1600% | 76% | -52% | -27% | +574% | +61% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 65% | +3634% | +179% | 28% | -66% | -24% | +296% | +266% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 40% | +3341% | +273% | 37% | -48% | +63% | +129% | +822% |
| TDG | 2012-01-12 → 2025-12-31 | 14.0 | 3 | 51% | +3060% | +291% | 40% | -63% | -9% | +304% | +189% |
| AXON | 2014-01-14 → 2026-06-30 | 12.5 | 7 | 55% | +3002% | +47% | 11% | -60% | -44% | +167% | +55% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 3 | 18% | +2893% | +78% | 17% | -54% | +0% | +45% | +388% |
| NVMI.TA | 2016-05-11 → 2026-10-30 | 10.5 | 3 | 51% | +2671% | +93% | 20% | -52% | -19% | +116% | +280% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 11 | 62% | +2351% | +385% | 49% | -69% | -23% | +489% | +13% |
| CDNS | 2012-11-07 → 2024-09-30 | 11.9 | 2 | 8% | +2022% | -10% | -3% | -32% | -13% | +4% | +2249% |
| ODFL | 2012-10-19 → 2023-06-30 | 10.7 | 2 | 31% | +1773% | +159% | 32% | -38% | +18% | +119% | +623% |
| META | 2013-08-15 → 2025-12-31 | 12.4 | 8 | 60% | +1718% | +234% | 42% | -77% | -15% | +134% | +25% |
| URI | 2012-12-24 → 2025-06-30 | 12.5 | 4 | 35% | +1622% | +100% | 24% | -64% | -9% | +64% | +17% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| SHOP.TO | 2017-10-20 → 2026-12-31 | 9.2 | 2 | 71% | +1551% | +853% | 80% | -85% | +45% | +555% | +73% |
| NOW | 2014-01-14 → 2025-09-30 | 11.7 | 6 | 71% | +1497% | +797% | 79% | -51% | -14% | +609% | +16% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 7 | 71% | +1443% | +301% | 51% | -48% | -23% | +178% | +26% |
| HEI | 2012-12-12 → 2024-12-24 | 12.0 | 4 | 32% | +1370% | +96% | 25% | -58% | -9% | +71% | +96% |
| TSLA | 2014-02-13 → 2022-11-30 | 8.8 | 3 | 48% | +1363% | +275% | 49% | -61% | -5% | +261% | +102% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| SMCI | 2014-06-11 → 2025-04-30 | 10.9 | 3 | 37% | +1307% | +229% | 45% | -85% | +5% | +158% | +131% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 69% | +1303% | +575% | 72% | -58% | -16% | +176% | +20% |
| AMZN | 2012-08-22 → 2021-10-04 | 9.1 | 6 | 57% | +1212% | +166% | 38% | -34% | -14% | +165% | +19% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 20% | +1130% | -5% | -2% | -56% | -13% | +7% | +237% |
| APO | 2013-06-21 → 2025-10-06 | 12.3 | 3 | 28% | +1048% | +55% | 18% | -57% | +11% | +25% | +187% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 7 | 69% | +986% | +398% | 67% | -51% | -14% | +243% | +10% |
| ISRG | 2012-01-31 → 2025-10-31 | 13.7 | 4 | 25% | +946% | +12% | 5% | -50% | -13% | +22% | +153% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 72% | +931% | +259% | 55% | -68% | -20% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 55% | +914% | +651% | 87% | -83% | -7% | +157% | +13% |
| XYZ | 2016-12-13 → 2022-03-31 | 5.3 | 3 | 95% | +864% | +301% | 61% | -69% | -48% | +218% | +59% |
| 0700.HK | 2012-08-22 → 2021-09-30 | 9.1 | 5 | 78% | +861% | +317% | 63% | -47% | +2% | +122% | +23% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers (no margin).** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 42; median capture 38%, median share of time held 55%, median round trips 4, median re-buy price vs the previous exit +37.6% (100% of re-entries above the exit price), median worst stock drawdown in the span -53% vs median worst trade -13%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 4 | 60% | +4069% | +1353% | 72% | -52% | -27% | +406% | +25% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 3 | 55% | +3634% | +10% | 3% | -66% | -23% | +54% | +561% |
| AVGO | 2015-12-29 → 2026-12-31 | 11.0 | 2 | 35% | +3341% | +149% | 26% | -48% | +53% | +63% | +1282% |
| TDG | 2012-01-12 → 2025-12-31 | 14.0 | 2 | 39% | +3060% | +260% | 37% | -63% | -11% | +304% | +778% |
| PWR | 2012-06-12 → 2026-12-31 | 14.6 | 3 | 18% | +2893% | +78% | 17% | -54% | +0% | +45% | +388% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 12 | 59% | +2351% | +308% | 44% | -69% | -23% | +196% | +14% |
| AXON | 2015-01-05 → 2026-06-30 | 11.5 | 7 | 51% | +2082% | +3% | 1% | -60% | -44% | +167% | +55% |
| ODFL | 2012-10-19 → 2023-06-30 | 10.7 | 2 | 31% | +1773% | +159% | 32% | -38% | +18% | +119% | +623% |
| SHOP.TO | 2017-11-15 → 2026-12-31 | 9.1 | 4 | 64% | +1638% | +548% | 65% | -85% | -3% | +286% | +31% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 8 | 53% | +1626% | +133% | 30% | -77% | -20% | +134% | +25% |
| FTAI | 2019-11-05 → 2026-12-31 | 7.2 | 2 | 33% | +1591% | -25% | -10% | -73% | -34% | +14% | +2151% |
| URI | 2012-12-24 → 2024-12-31 | 12.0 | 5 | 19% | +1503% | +48% | 14% | -64% | -9% | +55% | +48% |
| NOW | 2014-01-14 → 2025-09-30 | 11.7 | 6 | 66% | +1497% | +617% | 71% | -51% | -14% | +609% | +19% |
| PANW | 2014-02-07 → 2025-08-05 | 11.5 | 8 | 61% | +1443% | +280% | 49% | -48% | -23% | +130% | +25% |
| HEI | 2012-12-12 → 2024-12-24 | 12.0 | 4 | 21% | +1370% | +24% | 8% | -58% | -9% | +23% | +96% |
| TSLA | 2014-02-13 → 2022-11-30 | 8.8 | 3 | 48% | +1363% | +275% | 49% | -61% | -5% | +261% | +102% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 3 | 71% | +1331% | +78% | 22% | -48% | -14% | +81% | +243% |
| SMCI | 2014-06-11 → 2025-04-30 | 10.9 | 3 | 37% | +1307% | +229% | 45% | -85% | +5% | +158% | +131% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 6 | 69% | +1303% | +575% | 72% | -58% | -16% | +176% | +20% |
| AMZN | 2012-08-22 → 2021-10-04 | 9.1 | 6 | 57% | +1212% | +166% | 38% | -34% | -14% | +165% | +19% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 4 | 20% | +1130% | -5% | -2% | -56% | -13% | +7% | +237% |
| APO | 2013-06-21 → 2025-03-06 | 11.7 | 3 | 24% | +1112% | +63% | 20% | -57% | +12% | +25% | +187% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 7 | 63% | +986% | +330% | 61% | -51% | -14% | +196% | +10% |
| ISRG | 2012-01-31 → 2025-10-31 | 13.7 | 4 | 16% | +946% | -16% | -8% | -50% | -13% | +6% | +215% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 61% | +931% | +342% | 64% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 6 | 55% | +914% | +651% | 87% | -83% | -7% | +157% | +13% |
| XYZ | 2016-12-13 → 2022-03-31 | 5.3 | 3 | 95% | +864% | +301% | 61% | -69% | -48% | +218% | +59% |
| 0700.HK | 2012-08-22 → 2021-09-30 | 9.1 | 7 | 72% | +861% | +173% | 44% | -47% | -8% | +56% | +23% |
| NVMI.TA | 2016-05-11 → 2022-03-02 | 5.8 | 2 | 48% | +845% | +61% | 21% | -35% | -17% | +94% | +486% |
| NFLX | 2014-01-29 → 2021-04-27 | 7.2 | 4 | 87% | +784% | +199% | 50% | -44% | -15% | +231% | +34% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8 by RS.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 39; median capture 35%, median share of time held 46%, median round trips 5, median re-buy price vs the previous exit +28.9% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +329% | 39% | -52% | -27% | +191% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 39% | +3634% | -5% | -1% | -66% | -17% | +18% | +161% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 10 | 37% | +2783% | +31% | 8% | -59% | -22% | +101% | +18% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 12 | 42% | +2351% | +219% | 36% | -69% | -23% | +118% | +12% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 21% | +2059% | -36% | -14% | -73% | -34% | +35% | +1100% |
| TSLA | 2014-02-13 → 2022-08-31 | 8.5 | 3 | 39% | +1971% | +393% | 53% | -61% | -5% | +411% | +108% |
| ODFL | 2012-10-19 → 2023-06-30 | 10.7 | 2 | 27% | +1773% | +163% | 33% | -38% | +11% | +136% | +613% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +94% | 23% | -77% | -20% | +74% | +22% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 9 | 57% | +1578% | +391% | 56% | -51% | -14% | +243% | +16% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 5 | 19% | +1555% | +53% | 15% | -64% | -9% | +55% | +48% |
| HEI | 2012-12-12 → 2024-12-24 | 12.0 | 4 | 17% | +1370% | +53% | 16% | -58% | -9% | +33% | +83% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 62% | +1331% | +5% | 2% | -48% | -14% | +15% | +70% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 7 | 58% | +1303% | +472% | 66% | -58% | -16% | +140% | +18% |
| SHOP.TO | 2017-11-15 → 2026-01-26 | 8.2 | 5 | 54% | +1291% | +723% | 80% | -85% | -23% | +661% | +21% |
| SMCI | 2014-06-11 → 2024-12-31 | 10.6 | 3 | 27% | +1246% | +237% | 47% | -85% | +0% | +158% | +121% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 6 | 44% | +1234% | +148% | 35% | -34% | -13% | +142% | +19% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 8 | 59% | +1209% | +338% | 57% | -47% | -10% | +81% | +17% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 7 | 59% | +1178% | +284% | 53% | -48% | -23% | +130% | +26% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 3 | 13% | +1130% | -9% | -4% | -56% | -13% | +7% | +269% |
| XYZ | 2016-12-13 → 2021-12-31 | 5.0 | 4 | 80% | +1048% | +262% | 53% | -62% | -45% | +340% | +32% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 11 | 52% | +986% | +85% | 26% | -51% | -24% | +83% | +21% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 7 | 45% | +914% | +408% | 70% | -83% | -7% | +91% | +25% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 7 | 71% | +856% | +184% | 46% | -37% | -21% | +180% | +22% |
| NVMI.TA | 2016-05-11 → 2022-03-02 | 5.8 | 2 | 46% | +845% | +91% | 29% | -35% | -17% | +130% | +395% |
| APO | 2013-06-21 → 2024-08-08 | 11.1 | 3 | 19% | +819% | +34% | 13% | -57% | -11% | +35% | +173% |
| NFLX | 2014-01-29 → 2021-04-27 | 7.2 | 5 | 75% | +784% | +115% | 35% | -44% | -15% | +151% | +37% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + growth vs peers, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 40; median capture 36%, median share of time held 46%, median round trips 5, median re-buy price vs the previous exit +29.3% (100% of re-entries above the exit price), median worst stock drawdown in the span -52% vs median worst trade -14%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +329% | 39% | -52% | -27% | +191% | +35% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 5 | 38% | +3634% | +1% | 0% | -66% | -16% | +24% | +160% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 24% | +3042% | +687% | 60% | -72% | +31% | +158% | +121% |
| AXON | 2015-01-05 → 2025-09-08 | 10.7 | 10 | 37% | +2783% | +31% | 8% | -59% | -22% | +101% | +18% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 12 | 42% | +2351% | +219% | 36% | -69% | -23% | +118% | +12% |
| FTAI | 2019-11-05 → 2026-04-27 | 6.5 | 3 | 15% | +2059% | -49% | -22% | -73% | -42% | +35% | +1119% |
| ODFL | 2012-10-19 → 2023-06-30 | 10.7 | 2 | 27% | +1773% | +163% | 33% | -38% | +11% | +136% | +613% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 36% | +1738% | +337% | 51% | -61% | -5% | +353% | +108% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 9 | 50% | +1626% | +94% | 23% | -77% | -20% | +74% | +22% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 9 | 57% | +1578% | +391% | 56% | -51% | -14% | +243% | +16% |
| URI | 2012-12-24 → 2024-12-24 | 12.0 | 5 | 19% | +1555% | +53% | 15% | -64% | -9% | +55% | +48% |
| HEI | 2012-12-12 → 2024-12-24 | 12.0 | 4 | 17% | +1370% | +53% | 16% | -58% | -9% | +33% | +83% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 7 | 55% | +1303% | +376% | 59% | -58% | -16% | +140% | +25% |
| SHOP.TO | 2017-11-15 → 2026-01-26 | 8.2 | 5 | 54% | +1291% | +723% | 80% | -85% | -23% | +661% | +21% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 6 | 44% | +1234% | +148% | 35% | -34% | -13% | +142% | +19% |
| PWR | 2012-06-12 → 2025-02-19 | 12.7 | 2 | 15% | +1228% | +77% | 22% | -54% | +22% | +45% | +652% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 8 | 59% | +1209% | +338% | 57% | -47% | -10% | +81% | +17% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 7 | 59% | +1178% | +284% | 53% | -48% | -23% | +130% | +26% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 3 | 13% | +1130% | -9% | -4% | -56% | -13% | +7% | +269% |
| XYZ | 2016-12-13 → 2021-12-16 | 5.0 | 5 | 74% | +1079% | +192% | 43% | -62% | -45% | +317% | +30% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 11 | 52% | +986% | +85% | 26% | -51% | -24% | +83% | +21% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +321% | 62% | -68% | -2% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 7 | 45% | +914% | +408% | 70% | -83% | -7% | +91% | +25% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 7 | 71% | +856% | +184% | 46% | -37% | -21% | +180% | +22% |
| NVMI.TA | 2016-05-11 → 2022-03-02 | 5.8 | 2 | 46% | +845% | +91% | 29% | -35% | -17% | +130% | +395% |
| APO | 2013-06-21 → 2024-08-08 | 11.1 | 3 | 19% | +819% | +34% | 13% | -57% | -11% | +35% | +173% |
| NFLX | 2014-01-29 → 2021-04-27 | 7.2 | 5 | 67% | +784% | +67% | 23% | -44% | -15% | +95% | +56% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |

**Mega-winner capture — G15.Q75.G67, 5-day confirmation, exits on Caution/Exit (5 sessions), re-entry on the next buy state held 5 sessions; breaker/eligibility: storm, franchise core RS + 2 of 3, top 8, stop -40%.** Buy-and-hold = the stock from the rule's first entry to its last exit; strategy = the rule's trades in that name compounded; capture = log-return share. Names with buy-and-hold ≥ +500% over their span: 37; median capture 33%, median share of time held 50%, median round trips 5, median re-buy price vs the previous exit +27.2% (100% of re-entries above the exit price), median worst stock drawdown in the span -51% vs median worst trade -15%.

| Ticker | Span | Years | Trades | Time held | Buy & hold | Strategy (compounded) | Capture | Stock max DD | Worst trade | Best trade | Re-buy vs exit (median) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ANET | 2015-06-18 → 2026-12-31 | 11.5 | 8 | 47% | +4069% | +346% | 40% | -52% | -27% | +191% | +35% |
| AXON | 2014-01-14 → 2025-09-08 | 11.6 | 11 | 33% | +3999% | -17% | -5% | -59% | -27% | +45% | +31% |
| NVDA | 2017-12-27 → 2026-11-05 | 8.9 | 6 | 44% | +3634% | +73% | 15% | -66% | -16% | +161% | +48% |
| AVGO | 2015-12-29 → 2026-08-20 | 10.6 | 3 | 23% | +3131% | +36% | 9% | -48% | -12% | +74% | +853% |
| SMCI | 2014-06-11 → 2024-07-24 | 10.1 | 3 | 22% | +3042% | +665% | 59% | -72% | +27% | +158% | +125% |
| MELI | 2012-03-23 → 2025-08-14 | 13.4 | 13 | 40% | +2351% | +95% | 21% | -69% | -27% | +75% | +13% |
| TSLA | 2014-02-13 → 2022-05-11 | 8.2 | 3 | 36% | +1738% | +337% | 51% | -61% | -5% | +353% | +108% |
| META | 2013-08-15 → 2025-11-04 | 12.2 | 10 | 53% | +1626% | +80% | 21% | -77% | -20% | +74% | +25% |
| NOW | 2014-01-14 → 2025-07-16 | 11.5 | 11 | 52% | +1578% | +182% | 37% | -51% | -14% | +104% | +19% |
| HEI | 2012-12-12 → 2024-12-24 | 12.0 | 3 | 10% | +1370% | +15% | 5% | -58% | -9% | +23% | +341% |
| PLTR | 2023-06-02 → 2026-12-31 | 3.6 | 4 | 61% | +1331% | +7% | 3% | -48% | -14% | +15% | +66% |
| URI | 2012-12-24 → 2024-06-17 | 11.5 | 4 | 18% | +1303% | +42% | 13% | -64% | -11% | +61% | +75% |
| DXCM | 2013-11-13 → 2024-06-05 | 10.6 | 8 | 50% | +1303% | +441% | 64% | -58% | -16% | +140% | +23% |
| AMZN | 2012-08-22 → 2021-08-17 | 9.0 | 6 | 43% | +1234% | +144% | 34% | -34% | -13% | +139% | +19% |
| SHOP.TO | 2017-10-20 → 2026-01-26 | 8.3 | 5 | 57% | +1220% | +693% | 80% | -85% | -23% | +527% | +22% |
| 0700.HK | 2012-08-22 → 2021-04-26 | 8.7 | 8 | 59% | +1209% | +338% | 57% | -47% | -10% | +81% | +17% |
| PANW | 2014-02-07 → 2024-03-08 | 10.1 | 8 | 57% | +1178% | +130% | 33% | -48% | -23% | +54% | +27% |
| ASML.AS | 2012-02-14 → 2023-08-17 | 11.5 | 3 | 13% | +1130% | -9% | -4% | -56% | -13% | +7% | +269% |
| XYZ | 2016-12-13 → 2021-12-16 | 5.0 | 5 | 74% | +1079% | +192% | 43% | -62% | -45% | +317% | +30% |
| FTNT | 2012-04-09 → 2023-08-10 | 11.3 | 13 | 51% | +986% | +26% | 10% | -51% | -23% | +83% | +23% |
| CRWD | 2020-06-24 → 2026-12-31 | 6.5 | 5 | 54% | +931% | +307% | 60% | -68% | -5% | +68% | +38% |
| NET | 2020-09-25 → 2026-12-31 | 6.3 | 7 | 45% | +914% | +408% | 70% | -83% | -7% | +91% | +25% |
| VEEV | 2015-02-10 → 2021-10-01 | 6.6 | 8 | 66% | +856% | +104% | 31% | -37% | -21% | +50% | +24% |
| NVMI.TA | 2016-05-11 → 2022-04-05 | 5.9 | 2 | 43% | +825% | +94% | 30% | -35% | -19% | +138% | +378% |
| NFLX | 2014-01-29 → 2021-04-27 | 7.2 | 5 | 62% | +784% | +102% | 32% | -44% | -10% | +98% | +51% |
| GMAB.CO | 2014-02-21 → 2023-02-16 | 9.0 | 5 | 52% | +777% | +264% | 60% | -48% | -21% | +321% | +17% |
| FTAI | 2019-11-05 → 2025-01-22 | 5.2 | 2 | 8% | +754% | -62% | -45% | -73% | -42% | -34% | +2151% |
| VIPS | 2013-04-02 → 2015-06-05 | 2.2 | 2 | 99% | +732% | +600% | 92% | -30% | +7% | +553% | +19% |
| MPWR | 2015-11-03 → 2023-09-15 | 7.9 | 4 | 39% | +692% | +42% | 17% | -46% | -19% | +78% | +29% |
| GOOG | 2012-09-05 → 2022-01-20 | 9.4 | 6 | 58% | +687% | +157% | 46% | -31% | -15% | +79% | +18% |

**Franchise roster (relative strength + 2 of 3)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 24, 2013: 32, 2014: 36, 2015: 47, 2016: 38, 2017: 33, 2018: 33, 2019: 35, 2020: 36, 2021: 50, 2022: 48, 2023: 37, 2024: 48, 2025: 48, 2026: 43. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AXON | 2013-09-30 | 2026-05-31 | 87 | 2013, 2014, 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| SHOP.TO | 2017-08-31 | 2026-07-31 | 79 | 2017, 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| ANET | 2017-07-31 | 2026-12-31 | 76 | 2017, 2018, 2019, 2022, 2023, 2024, 2025, 2026 |
| NVDA | 2017-04-30 | 2026-05-31 | 75 | 2017, 2018, 2019, 2021, 2022, 2023, 2024, 2025, 2026 |
| MPWR | 2014-11-30 | 2022-10-31 | 72 | 2014, 2015, 2016, 2017, 2018, 2020, 2021, 2022 |
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| TDG | 2012-11-30 | 2025-10-31 | 70 | 2012, 2013, 2015, 2016, 2019, 2020, 2024, 2025 |
| AVGO | 2015-01-30 | 2026-12-31 | 65 | 2015, 2016, 2017, 2018, 2024, 2025, 2026 |
| NOW | 2014-12-31 | 2025-07-31 | 65 | 2014, 2015, 2018, 2019, 2020, 2021, 2024, 2025 |
| GMAB.CO | 2013-11-29 | 2021-11-30 | 64 | 2013, 2014, 2015, 2016, 2017, 2020, 2021 |
| FTNT | 2012-11-30 | 2023-04-30 | 61 | 2012, 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| MELI | 2017-07-31 | 2024-11-29 | 60 | 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| ADBE | 2016-09-30 | 2021-08-31 | 60 | 2016, 2017, 2018, 2019, 2020, 2021 |
| CPRT | 2017-05-31 | 2024-11-29 | 57 | 2017, 2018, 2019, 2020, 2021, 2024 |
| VEEV | 2017-03-31 | 2021-11-30 | 57 | 2017, 2018, 2019, 2020, 2021 |
| PANW | 2015-05-31 | 2025-06-30 | 55 | 2015, 2016, 2022, 2023, 2024, 2025 |
| NFLX | 2013-12-31 | 2019-10-31 | 53 | 2013, 2014, 2015, 2016, 2017, 2018, 2019 |
| NVMI.TA | 2017-11-30 | 2026-09-30 | 52 | 2017, 2018, 2021, 2022, 2025, 2026 |
| META | 2014-09-30 | 2025-11-30 | 52 | 2014, 2015, 2016, 2017, 2024, 2025 |
| 0700.HK | 2014-01-31 | 2021-08-31 | 50 | 2014, 2015, 2017, 2018, 2021 |
| REGN | 2012-11-30 | 2023-10-31 | 48 | 2012, 2013, 2014, 2015, 2016, 2023 |
| TEAM | 2018-06-29 | 2022-05-31 | 48 | 2018, 2019, 2020, 2021, 2022 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| AMZN | 2016-05-31 | 2021-08-31 | 45 | 2016, 2017, 2018, 2019, 2021 |
| URI | 2013-07-31 | 2025-05-30 | 45 | 2013, 2014, 2015, 2023, 2024, 2025 |
| TSLA | 2013-12-31 | 2022-10-31 | 45 | 2013, 2014, 2015, 2020, 2021, 2022 |
| NTRA | 2021-01-31 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| ISRG | 2012-11-30 | 2025-09-30 | 44 | 2012, 2013, 2017, 2018, 2019, 2024, 2025 |
| FTAI | 2018-02-28 | 2026-12-31 | 43 | 2018, 2023, 2024, 2025, 2026 |
| KLAC | 2020-04-30 | 2023-03-31 | 36 | 2020, 2021, 2022, 2023 |
| TWLO | 2019-03-31 | 2022-02-28 | 36 | 2019, 2020, 2021, 2022 |
| HEI | 2017-08-31 | 2023-08-31 | 36 | 2017, 2018, 2019, 2020, 2023 |
| BX | 2013-12-31 | 2023-02-28 | 34 | 2013, 2014, 2015, 2021, 2022, 2023 |
| PWR | 2023-06-30 | 2026-12-31 | 34 | 2023, 2024, 2025, 2026 |
| GILD | 2013-03-31 | 2015-12-31 | 34 | 2013, 2014, 2015 |
| SSNC | 2013-11-29 | 2016-08-31 | 34 | 2013, 2014, 2015, 2016 |
| ULTA | 2012-11-30 | 2023-04-30 | 33 | 2012, 2013, 2016, 2017, 2022, 2023 |
| ODFL | 2012-11-30 | 2023-05-31 | 33 | 2012, 2013, 2014, 2015, 2022, 2023 |
| CRWD | 2021-09-30 | 2026-12-31 | 32 | 2021, 2022, 2024, 2025, 2026 |
| HTHT | 2016-11-30 | 2019-06-30 | 32 | 2016, 2017, 2018, 2019 |

**Franchise roster (RS + growth vs peers (no margin))** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 15, 2013: 19, 2014: 25, 2015: 37, 2016: 28, 2017: 23, 2018: 27, 2019: 25, 2020: 22, 2021: 38, 2022: 32, 2023: 15, 2024: 31, 2025: 38, 2026: 35. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| AXON | 2015-01-30 | 2026-05-31 | 71 | 2015, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026 |
| DXCM | 2014-01-31 | 2022-01-31 | 71 | 2014, 2015, 2016, 2017, 2019, 2020, 2021, 2022 |
| SHOP.TO | 2018-10-31 | 2026-07-31 | 65 | 2018, 2019, 2020, 2021, 2022, 2024, 2025, 2026 |
| NVDA | 2017-07-31 | 2026-05-31 | 60 | 2017, 2018, 2019, 2021, 2022, 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2026-12-31 | 58 | 2017, 2018, 2019, 2024, 2025, 2026 |
| VEEV | 2017-05-31 | 2021-11-30 | 55 | 2017, 2018, 2019, 2020, 2021 |
| FTNT | 2015-08-31 | 2023-04-30 | 55 | 2015, 2016, 2019, 2020, 2021, 2022, 2023 |
| AVGO | 2015-06-30 | 2026-12-31 | 54 | 2015, 2016, 2017, 2018, 2025, 2026 |
| NOW | 2018-06-29 | 2025-07-31 | 53 | 2018, 2019, 2020, 2021, 2024, 2025 |
| NFLX | 2013-12-31 | 2019-10-31 | 53 | 2013, 2014, 2015, 2016, 2017, 2018, 2019 |
| MELI | 2017-07-31 | 2024-11-29 | 50 | 2017, 2018, 2019, 2020, 2021, 2022, 2024 |
| MPWR | 2015-06-30 | 2022-10-31 | 48 | 2015, 2016, 2017, 2021, 2022 |
| FIX | 2023-03-31 | 2026-12-31 | 46 | 2023, 2024, 2025, 2026 |
| AMZN | 2016-05-31 | 2021-08-31 | 45 | 2016, 2017, 2018, 2019, 2021 |
| TSLA | 2013-12-31 | 2022-10-31 | 45 | 2013, 2014, 2015, 2020, 2021, 2022 |
| TDG | 2012-11-30 | 2025-10-31 | 44 | 2012, 2013, 2015, 2016, 2025 |
| NTRA | 2021-01-31 | 2026-12-31 | 44 | 2021, 2022, 2024, 2025, 2026 |
| FTAI | 2018-02-28 | 2026-12-31 | 43 | 2018, 2023, 2024, 2025, 2026 |
| TEAM | 2018-12-31 | 2022-05-31 | 42 | 2018, 2019, 2020, 2021, 2022 |
| ADBE | 2018-02-28 | 2021-07-30 | 42 | 2018, 2019, 2020, 2021 |
| REGN | 2012-12-31 | 2016-04-29 | 41 | 2012, 2013, 2014, 2015, 2016 |
| 0700.HK | 2015-02-27 | 2021-08-31 | 37 | 2015, 2017, 2018, 2021 |
| GMAB.CO | 2014-11-30 | 2021-09-30 | 36 | 2014, 2015, 2016, 2017, 2020, 2021 |
| TWLO | 2019-03-31 | 2022-02-28 | 36 | 2019, 2020, 2021, 2022 |
| PANW | 2015-11-30 | 2025-06-30 | 35 | 2015, 2016, 2022, 2023, 2024, 2025 |
| PWR | 2023-06-30 | 2026-12-31 | 34 | 2023, 2024, 2025, 2026 |
| ILMN | 2014-01-31 | 2019-09-30 | 32 | 2014, 2015, 2019 |
| HTHT | 2016-11-30 | 2019-06-30 | 32 | 2016, 2017, 2018, 2019 |
| PLTR | 2024-06-30 | 2026-12-31 | 31 | 2024, 2025, 2026 |
| INCY | 2014-03-31 | 2016-07-31 | 29 | 2014, 2015, 2016 |
| ODFL | 2012-12-31 | 2023-05-31 | 28 | 2012, 2013, 2014, 2015, 2022, 2023 |
| XYZ | 2018-10-31 | 2022-02-28 | 28 | 2018, 2019, 2021, 2022 |
| ISRG | 2012-11-30 | 2025-09-30 | 27 | 2012, 2013, 2018, 2019, 2024, 2025 |
| SMCI | 2015-01-30 | 2025-03-31 | 27 | 2015, 2024, 2025 |
| ULTA | 2012-11-30 | 2017-09-29 | 25 | 2012, 2013, 2016, 2017 |
| META | 2015-10-30 | 2017-10-31 | 25 | 2015, 2016, 2017 |
| GAPB.MX | 2016-04-29 | 2023-11-30 | 24 | 2016, 2017, 2022, 2023 |
| PYPL | 2018-10-31 | 2021-12-31 | 24 | 2018, 2019, 2021 |
| CNC | 2012-11-30 | 2016-10-31 | 24 | 2012, 2014, 2015, 2016 |
| KKR | 2021-06-30 | 2025-01-31 | 23 | 2021, 2022, 2024, 2025 |

**Franchise roster (RS + growth vs peers, top 8 by RS)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 10, 2013: 16, 2014: 20, 2015: 21, 2016: 20, 2017: 19, 2018: 21, 2019: 12, 2020: 15, 2021: 17, 2022: 19, 2023: 15, 2024: 22, 2025: 18, 2026: 18. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2020-12-31 | 50 | 2014, 2015, 2016, 2019, 2020 |
| NVDA | 2017-07-31 | 2025-07-31 | 41 | 2017, 2018, 2021, 2022, 2024, 2025 |
| FIX | 2023-03-31 | 2026-12-31 | 39 | 2023, 2024, 2025, 2026 |
| NFLX | 2013-12-31 | 2019-04-30 | 39 | 2013, 2014, 2015, 2016, 2017, 2018, 2019 |
| TSLA | 2013-12-31 | 2022-09-30 | 35 | 2013, 2014, 2015, 2020, 2021, 2022 |
| SHOP.TO | 2018-10-31 | 2021-08-31 | 33 | 2018, 2019, 2020, 2021 |
| VEEV | 2017-05-31 | 2020-10-30 | 32 | 2017, 2018, 2019, 2020 |
| AXON | 2015-01-30 | 2025-06-30 | 28 | 2015, 2018, 2019, 2023, 2024, 2025 |
| AVGO | 2015-06-30 | 2017-11-30 | 25 | 2015, 2016, 2017 |
| MELI | 2017-07-31 | 2021-02-28 | 25 | 2017, 2018, 2020, 2021 |
| INCY | 2014-03-31 | 2016-05-31 | 25 | 2014, 2015, 2016 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2026-12-31 | 25 | 2017, 2018, 2024, 2025, 2026 |
| NOW | 2018-06-29 | 2020-10-30 | 25 | 2018, 2019, 2020 |
| TWLO | 2019-03-31 | 2021-07-30 | 24 | 2019, 2020, 2021 |
| REGN | 2012-12-31 | 2016-01-31 | 24 | 2012, 2013, 2014, 2015, 2016 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| FTNT | 2015-08-31 | 2023-03-31 | 23 | 2015, 2019, 2020, 2021, 2022, 2023 |
| MPWR | 2015-09-30 | 2022-09-30 | 22 | 2015, 2016, 2017, 2021, 2022 |
| FTAI | 2023-12-31 | 2026-01-30 | 21 | 2023, 2024, 2025, 2026 |
| RKLB | 2025-05-30 | 2026-12-31 | 20 | 2025, 2026 |
| TEAM | 2018-12-31 | 2020-07-31 | 20 | 2018, 2019, 2020 |
| ILMN | 2014-01-31 | 2015-07-31 | 19 | 2014, 2015 |
| PANW | 2015-11-30 | 2024-06-30 | 19 | 2015, 2016, 2022, 2023, 2024 |
| NTRA | 2021-01-31 | 2026-10-30 | 19 | 2021, 2024, 2025, 2026 |
| CRDO | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| ULTA | 2012-11-30 | 2017-06-30 | 18 | 2012, 2013, 2016, 2017 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| GAPB.MX | 2016-05-31 | 2023-11-30 | 18 | 2016, 2022, 2023 |
| CLS.TO | 2025-07-31 | 2026-11-30 | 17 | 2025, 2026 |
| AMZN | 2016-05-31 | 2018-10-31 | 17 | 2016, 2017, 2018 |
| ODFL | 2013-02-28 | 2023-05-31 | 16 | 2013, 2014, 2022, 2023 |
| SMCI | 2015-01-30 | 2024-11-29 | 16 | 2015, 2024 |
| CNC | 2014-12-31 | 2016-05-31 | 15 | 2014, 2015, 2016 |
| CVNA | 2020-08-31 | 2021-11-30 | 15 | 2020, 2021 |
| VRTX | 2018-07-31 | 2024-02-29 | 14 | 2018, 2023, 2024 |
| ZS | 2020-11-30 | 2022-02-28 | 14 | 2020, 2021, 2022 |
| ASURB.MX | 2013-01-31 | 2023-08-31 | 14 | 2013, 2023 |
| GMAB.CO | 2015-02-27 | 2017-06-30 | 14 | 2015, 2016, 2017 |
| TFII.TO | 2012-11-30 | 2023-03-31 | 14 | 2012, 2013, 2022, 2023 |

**Franchise roster (RS + growth vs peers, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 10, 2013: 16, 2014: 20, 2015: 21, 2016: 20, 2017: 19, 2018: 21, 2019: 12, 2020: 15, 2021: 17, 2022: 19, 2023: 15, 2024: 22, 2025: 18, 2026: 18. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| DXCM | 2014-01-31 | 2020-12-31 | 50 | 2014, 2015, 2016, 2019, 2020 |
| NVDA | 2017-07-31 | 2025-07-31 | 41 | 2017, 2018, 2021, 2022, 2024, 2025 |
| FIX | 2023-03-31 | 2026-12-31 | 39 | 2023, 2024, 2025, 2026 |
| NFLX | 2013-12-31 | 2019-04-30 | 39 | 2013, 2014, 2015, 2016, 2017, 2018, 2019 |
| TSLA | 2013-12-31 | 2022-09-30 | 35 | 2013, 2014, 2015, 2020, 2021, 2022 |
| SHOP.TO | 2018-10-31 | 2021-08-31 | 33 | 2018, 2019, 2020, 2021 |
| VEEV | 2017-05-31 | 2020-10-30 | 32 | 2017, 2018, 2019, 2020 |
| AXON | 2015-01-30 | 2025-06-30 | 28 | 2015, 2018, 2019, 2023, 2024, 2025 |
| AVGO | 2015-06-30 | 2017-11-30 | 25 | 2015, 2016, 2017 |
| MELI | 2017-07-31 | 2021-02-28 | 25 | 2017, 2018, 2020, 2021 |
| INCY | 2014-03-31 | 2016-05-31 | 25 | 2014, 2015, 2016 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| ANET | 2017-08-31 | 2026-12-31 | 25 | 2017, 2018, 2024, 2025, 2026 |
| NOW | 2018-06-29 | 2020-10-30 | 25 | 2018, 2019, 2020 |
| TWLO | 2019-03-31 | 2021-07-30 | 24 | 2019, 2020, 2021 |
| REGN | 2012-12-31 | 2016-01-31 | 24 | 2012, 2013, 2014, 2015, 2016 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| FTNT | 2015-08-31 | 2023-03-31 | 23 | 2015, 2019, 2020, 2021, 2022, 2023 |
| MPWR | 2015-09-30 | 2022-09-30 | 22 | 2015, 2016, 2017, 2021, 2022 |
| FTAI | 2023-12-31 | 2026-01-30 | 21 | 2023, 2024, 2025, 2026 |
| RKLB | 2025-05-30 | 2026-12-31 | 20 | 2025, 2026 |
| TEAM | 2018-12-31 | 2020-07-31 | 20 | 2018, 2019, 2020 |
| ILMN | 2014-01-31 | 2015-07-31 | 19 | 2014, 2015 |
| PANW | 2015-11-30 | 2024-06-30 | 19 | 2015, 2016, 2022, 2023, 2024 |
| NTRA | 2021-01-31 | 2026-10-30 | 19 | 2021, 2024, 2025, 2026 |
| CRDO | 2025-05-30 | 2026-11-30 | 19 | 2025, 2026 |
| ULTA | 2012-11-30 | 2017-06-30 | 18 | 2012, 2013, 2016, 2017 |
| XYZ | 2018-10-31 | 2021-11-30 | 18 | 2018, 2019, 2021 |
| GAPB.MX | 2016-05-31 | 2023-11-30 | 18 | 2016, 2022, 2023 |
| CLS.TO | 2025-07-31 | 2026-11-30 | 17 | 2025, 2026 |
| AMZN | 2016-05-31 | 2018-10-31 | 17 | 2016, 2017, 2018 |
| ODFL | 2013-02-28 | 2023-05-31 | 16 | 2013, 2014, 2022, 2023 |
| SMCI | 2015-01-30 | 2024-11-29 | 16 | 2015, 2024 |
| CNC | 2014-12-31 | 2016-05-31 | 15 | 2014, 2015, 2016 |
| CVNA | 2020-08-31 | 2021-11-30 | 15 | 2020, 2021 |
| VRTX | 2018-07-31 | 2024-02-29 | 14 | 2018, 2023, 2024 |
| ZS | 2020-11-30 | 2022-02-28 | 14 | 2020, 2021, 2022 |
| ASURB.MX | 2013-01-31 | 2023-08-31 | 14 | 2013, 2023 |
| GMAB.CO | 2015-02-27 | 2017-06-30 | 14 | 2015, 2016, 2017 |
| TFII.TO | 2012-11-30 | 2023-03-31 | 14 | 2012, 2013, 2022, 2023 |

**Franchise roster (RS + 2 of 3, top 8, stop -40%)** — names that met the test at some month-end; names flagged per year: 2011: 0, 2012: 11, 2013: 23, 2014: 18, 2015: 18, 2016: 22, 2017: 19, 2018: 21, 2019: 15, 2020: 18, 2021: 19, 2022: 24, 2023: 23, 2024: 22, 2025: 17, 2026: 18. Longest-standing:

| Ticker | First | Last | Month-ends flagged | Years |
|---|---|---|---:|---|
| NVDA | 2017-04-30 | 2025-07-31 | 47 | 2017, 2018, 2021, 2022, 2023, 2024, 2025 |
| SHOP.TO | 2017-08-31 | 2021-08-31 | 46 | 2017, 2018, 2019, 2020, 2021 |
| DXCM | 2014-01-31 | 2020-12-31 | 43 | 2014, 2015, 2016, 2019, 2020 |
| FIX | 2023-03-31 | 2026-12-31 | 38 | 2023, 2024, 2025, 2026 |
| ANET | 2017-07-31 | 2026-12-31 | 37 | 2017, 2018, 2022, 2023, 2024, 2026 |
| GMAB.CO | 2013-11-29 | 2017-06-30 | 35 | 2013, 2014, 2015, 2016, 2017 |
| AXON | 2013-09-30 | 2025-06-30 | 33 | 2013, 2014, 2015, 2018, 2019, 2023, 2024, 2025 |
| TSLA | 2013-12-31 | 2022-06-30 | 33 | 2013, 2014, 2020, 2021, 2022 |
| NFLX | 2013-12-31 | 2019-02-28 | 31 | 2013, 2014, 2015, 2016, 2018, 2019 |
| VEEV | 2017-03-31 | 2020-10-30 | 28 | 2017, 2018, 2019, 2020 |
| PLTR | 2024-06-30 | 2026-08-31 | 25 | 2024, 2025, 2026 |
| AVGO | 2015-01-30 | 2024-12-31 | 25 | 2015, 2016, 2017, 2024 |
| PANW | 2015-05-31 | 2023-11-30 | 24 | 2015, 2016, 2022, 2023 |
| HTHT | 2016-11-30 | 2018-11-30 | 24 | 2016, 2017, 2018 |
| TEAM | 2018-07-31 | 2020-05-31 | 23 | 2018, 2019, 2020 |
| CRDO | 2025-02-28 | 2026-11-30 | 22 | 2025, 2026 |
| ASURB.MX | 2012-12-31 | 2023-07-31 | 22 | 2012, 2013, 2022, 2023 |
| MELI | 2017-07-31 | 2020-11-30 | 20 | 2017, 2018, 2019, 2020 |
| RKLB | 2025-05-30 | 2026-12-31 | 20 | 2025, 2026 |
| APP | 2024-11-29 | 2026-05-31 | 19 | 2024, 2025, 2026 |
| ULTA | 2012-11-30 | 2023-02-28 | 19 | 2012, 2016, 2017, 2022, 2023 |
| TWLO | 2019-03-31 | 2021-07-30 | 19 | 2019, 2020, 2021 |
| FTAI | 2023-12-31 | 2026-01-30 | 19 | 2023, 2024, 2025, 2026 |
| INCY | 2014-03-31 | 2016-02-29 | 18 | 2014, 2015, 2016 |
| ILMN | 2014-01-31 | 2015-06-30 | 17 | 2014, 2015 |
| GILD | 2013-03-31 | 2014-10-31 | 17 | 2013, 2014 |
| OKTA | 2019-07-31 | 2020-11-30 | 17 | 2019, 2020 |
| XYZ | 2018-10-31 | 2021-11-30 | 17 | 2018, 2019, 2021 |
| CLS.TO | 2025-07-31 | 2026-11-30 | 17 | 2025, 2026 |
| FTNT | 2015-09-30 | 2022-10-31 | 16 | 2015, 2019, 2022 |
| GAPB.MX | 2016-06-30 | 2023-07-31 | 15 | 2016, 2022, 2023 |
| NVMI.TA | 2017-11-30 | 2022-07-31 | 15 | 2017, 2018, 2021, 2022 |
| REGN | 2012-11-30 | 2014-09-30 | 14 | 2012, 2013, 2014 |
| SE | 2020-12-31 | 2025-09-30 | 14 | 2020, 2021, 2025 |
| AMZN | 2016-05-31 | 2018-09-30 | 14 | 2016, 2017, 2018 |
| META | 2014-09-30 | 2024-10-31 | 14 | 2014, 2015, 2016, 2017, 2024 |
| 0700.HK | 2014-07-31 | 2018-02-28 | 14 | 2014, 2017, 2018 |
| ZS | 2020-06-30 | 2022-01-31 | 14 | 2020, 2021, 2022 |
| TDG | 2012-11-30 | 2020-02-28 | 14 | 2012, 2013, 2019, 2020 |
| CVNA | 2020-08-31 | 2021-10-31 | 13 | 2020, 2021 |

**Stock-level V-shape channel** (the storm rule's credit gate — HY OAS +1.5 points since the index peak, then 5% under its 1-month high — with each stock's own confirmation, stop and exit; a fall of 25%+ from the stock's own peak; one trade per stock per episode). Leverage variants: 1x all; 2x on the list's quality top quartile; 2x all; 3x top quartile; 3x top quartile + 2x rest; stop-sized (3x if the stop is within 5%, else 2x).

Episodes for G15.Q75.G67 (names on the list at entry; returns unlevered, per trade):

| Episode (index peak) | Trades | via third / double bottom | Median fall | Median stop gap | Win rate | Avg return | Median return | Stopped | Exit at peak | Kept on at 1x after | Top-quartile names | Median days |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018-08-29 | 16 | 10 / 6 | 42% | 6.7% | 56% | +12.3% | +11.1% | 7 | 8 | 4 | 1 | 85 |
| 2020-02-19 | 26 | 18 / 8 | 37% | 7.6% | 62% | +19.9% | +21.5% | 10 | 15 | 9 | 8 | 21 |
| 2025-02-19 | 26 | 16 / 10 | 40% | 5.7% | 50% | +21.0% | +9.6% | 13 | 12 | 8 | 8 | 50 |

The trades, G15.Q75.G67 (multiplier under '2x top-quartile'):

| Episode | Ticker | Stock peak (date) | Low (date) | Fall | Via | Entry (date, price) | Stop gap | Exit (date, price) | Reason | Return | Top quartile | Mult |
|---|---|---|---|---:|---|---|---:|---|---|---:|---|---:|
| 2018-08-29 | ZS | 47.26 (2018-08-27) | 32.25 (2018-11-20) | 32% | third | 2019-01-04, 41.77 | 10.8% | 2019-01-31, 48.37 | peak | +15.8% |  | 1x |
| 2018-08-29 | PANW | 38.54 (2018-08-29) | 27.24 (2018-11-19) | 29% | db | 2019-01-04, 30.73 | 7.8% | 2019-02-25, 38.98 | peak | +26.8% |  | 1x |
| 2018-08-29 | GAPB.MX | 7.54 (2018-04-18) | 4.73 (2018-11-26) | 37% | third | 2019-01-04, 6.10 | 7.1% | 2019-06-11, 7.69 | peak | +26.0% | yes | 2x |
| 2018-08-29 | MPWR | 139.97 (2018-08-29) | 97.79 (2018-10-24) | 30% | db | 2019-01-07, 109.23 | 8.4% | 2019-04-10, 140.51 | peak | +28.6% |  | 1x |
| 2018-08-29 | AMZN | 99.90 (2018-08-29) | 67.20 (2018-12-24) | 33% | third | 2019-01-07, 81.48 | 4.1% | 2019-07-10, 100.87 | peak | +23.8% |  | 1x |
| 2018-08-29 | NFLX | 41.90 (2018-07-09) | 23.39 (2018-12-24) | 44% | third | 2019-01-07, 31.53 | 6.3% | 2019-08-23, 29.14 | stop | -7.6% |  | 1x |
| 2018-08-29 | XYZ | 85.70 (2018-08-29) | 50.72 (2018-12-24) | 41% | db | 2019-01-07, 60.72 | 13.7% | 2020-01-07, 64.59 | time | +6.4% |  | 1x |
| 2018-08-29 | MCHP | 43.78 (2018-06-06) | 26.09 (2018-10-24) | 40% | third | 2019-01-10, 32.77 | 2.4% | 2019-01-14, 31.76 | stop | -3.1% |  | 1x |
| 2018-08-29 | 0700.HK | 53.12 (2018-01-23) | 28.20 (2018-10-30) | 47% | third | 2019-01-10, 36.82 | 0.8% | 2019-01-14, 36.00 | stop | -2.2% |  | 1x |
| 2018-08-29 | TCELL.IS | 3.01 (2018-01-23) | 1.07 (2018-09-05) | 65% | third | 2019-01-16, 1.83 | 6.1% | 2019-03-25, 1.67 | stop | -8.5% |  | 1x |
| 2018-08-29 | P | 26.56 (2018-08-24) | 14.80 (2018-12-24) | 44% | db | 2019-01-18, 17.77 | 13.2% | 2019-06-27, 15.35 | stop | -13.6% |  | 1x |
| 2018-08-29 | CVNA | 12.61 (2018-08-29) | 5.97 (2018-12-21) | 53% | db | 2019-01-24, 7.68 | 21.4% | 2019-04-11, 12.71 | peak | +65.5% |  | 1x |
| 2018-08-29 | COHR | 52.95 (2018-01-19) | 29.58 (2018-12-24) | 44% | db | 2019-01-31, 37.96 | 21.7% | 2019-11-14, 29.25 | stop | -22.9% |  | 1x |
| 2018-08-29 | META | 215.27 (2018-07-25) | 122.79 (2018-12-24) | 43% | third | 2019-02-01, 164.01 | 6.3% | 2020-01-09, 216.06 | peak | +31.7% |  | 1x |
| 2018-08-29 | ANET | 19.29 (2018-08-24) | 11.81 (2018-12-24) | 39% | third | 2019-02-12, 14.90 | 4.0% | 2019-03-21, 19.69 | peak | +32.1% |  | 1x |
| 2018-08-29 | ALNY | 148.54 (2018-03-20) | 62.67 (2018-12-24) | 58% | third | 2019-04-01, 91.83 | 0.6% | 2019-04-08, 90.17 | stop | -1.8% |  | 1x |
| 2020-02-19 | PDD | 43.53 (2019-11-05) | 31.77 (2020-03-18) | 27% | third | 2020-03-25, 37.26 | 4.2% | 2020-03-27, 35.32 | stop | -5.2% |  | 1x |
| 2020-02-19 | SHOP.TO | 54.22 (2020-02-19) | 33.23 (2020-03-16) | 39% | third | 2020-03-25, 43.94 | 8.5% | 2020-04-01, 38.80 | stop | -11.7% |  | 1x |
| 2020-02-19 | MDB | 180.09 (2020-02-19) | 98.97 (2020-03-16) | 45% | third | 2020-03-25, 134.30 | 6.2% | 2020-04-02, 125.08 | stop | -6.9% |  | 1x |
| 2020-02-19 | FTNT | 24.27 (2020-02-06) | 15.14 (2020-03-16) | 38% | third | 2020-03-25, 19.39 | 6.2% | 2020-05-07, 27.02 | peak | +39.4% | yes | 2x |
| 2020-02-19 | ZS | 88.21 (2019-07-26) | 39.50 (2020-03-12) | 55% | third | 2020-03-25, 59.13 | 5.7% | 2020-05-29, 98.09 | peak | +65.9% |  | 1x |
| 2020-02-19 | CVNA | 21.36 (2020-02-19) | 5.87 (2020-03-20) | 73% | third | 2020-03-26, 11.31 | 2.5% | 2020-03-27, 9.81 | stop | -13.3% |  | 1x |
| 2020-02-19 | ADSK | 210.76 (2020-02-19) | 136.00 (2020-03-12) | 35% | db | 2020-03-26, 160.88 | 11.8% | 2020-03-27, 141.57 | stop | -12.0% | yes | 2x |
| 2020-02-19 | APO | 43.49 (2020-01-23) | 20.23 (2020-03-23) | 53% | third | 2020-03-26, 32.05 | 12.7% | 2020-04-01, 25.47 | stop | -20.5% |  | 1x |
| 2020-02-19 | SE | 51.20 (2020-02-19) | 38.00 (2020-03-20) | 26% | third | 2020-03-26, 45.74 | 7.3% | 2020-04-03, 42.10 | stop | -8.0% |  | 1x |
| 2020-02-19 | OKTA | 140.53 (2019-07-26) | 96.08 (2020-03-16) | 32% | third | 2020-03-26, 123.30 | 10.1% | 2020-04-15, 142.47 | peak | +15.5% |  | 1x |
| 2020-02-19 | DXCM | 74.00 (2020-02-18) | 47.79 (2020-03-18) | 35% | third | 2020-03-26, 62.55 | 9.6% | 2020-04-16, 76.57 | peak | +22.4% |  | 1x |
| 2020-02-19 | ADBE | 383.28 (2020-02-19) | 285.00 (2020-03-12) | 26% | db | 2020-03-26, 322.67 | 11.4% | 2020-05-20, 383.63 | peak | +18.9% |  | 1x |
| 2020-02-19 | VEEV | 175.65 (2019-07-11) | 120.93 (2020-03-16) | 31% | third | 2020-03-27, 145.55 | 4.4% | 2020-04-17, 181.12 | peak | +24.4% | yes | 2x |
| 2020-02-19 | GMAB.CO | 242.38 (2020-02-11) | 171.59 (2020-03-16) | 29% | third | 2020-03-31, 203.39 | 4.0% | 2020-05-01, 245.20 | peak | +20.6% | yes | 2x |
| 2020-02-19 | NTRA | 40.40 (2019-11-19) | 17.27 (2020-03-18) | 57% | third | 2020-03-31, 29.86 | 16.3% | 2020-05-07, 43.51 | peak | +45.7% |  | 1x |
| 2020-02-19 | GOOGL | 75.47 (2020-02-19) | 52.17 (2020-03-23) | 31% | db | 2020-04-06, 58.56 | 7.6% | 2020-07-10, 76.17 | peak | +30.1% | yes | 2x |
| 2020-02-19 | GOOG | 75.56 (2020-02-19) | 52.29 (2020-03-23) | 31% | db | 2020-04-06, 58.74 | 7.5% | 2020-07-10, 76.30 | peak | +29.9% |  | 1x |
| 2020-02-19 | WDAY | 224.30 (2019-07-11) | 113.87 (2020-03-18) | 49% | db | 2020-04-08, 142.11 | 18.3% | 2020-08-28, 243.88 | peak | +71.6% | yes | 2x |
| 2020-02-19 | FIX | 55.35 (2019-04-16) | 28.96 (2020-03-23) | 48% | db | 2020-04-09, 36.58 | 17.2% | 2020-04-20, 29.82 | stop | -18.5% |  | 1x |
| 2020-02-19 | META | 220.94 (2020-01-29) | 144.51 (2020-03-16) | 35% | third | 2020-04-09, 173.40 | 2.0% | 2020-04-21, 169.05 | stop | -2.5% |  | 1x |
| 2020-02-19 | XYZ | 85.24 (2020-02-19) | 38.09 (2020-03-20) | 55% | third | 2020-04-09, 59.21 | 9.1% | 2020-06-02, 88.00 | peak | +48.6% |  | 1x |
| 2020-02-19 | CRM | 188.73 (2020-02-19) | 121.63 (2020-03-16) | 36% | third | 2020-04-09, 151.23 | 4.8% | 2020-07-06, 193.47 | peak | +27.9% |  | 1x |
| 2020-02-19 | NOW | 71.54 (2020-02-19) | 49.91 (2020-04-03) | 30% | third | 2020-04-15, 59.18 | 3.5% | 2020-05-05, 74.13 | peak | +25.3% | yes | 2x |
| 2020-02-19 | INSM | 33.98 (2020-02-05) | 13.63 (2020-03-23) | 60% | db | 2020-04-17, 19.33 | 27.0% | 2020-09-16, 34.50 | peak | +78.5% |  | 1x |
| 2020-02-19 | P | 23.38 (2019-04-03) | 8.76 (2020-03-18) | 63% | third | 2020-04-27, 14.24 | 4.3% | 2020-05-01, 13.37 | stop | -6.1% |  | 1x |
| 2020-02-19 | GAPB.MX | 9.94 (2020-01-15) | 3.36 (2020-03-23) | 66% | db | 2020-05-06, 5.05 | 32.5% | 2021-05-06, 7.98 | time | +57.9% | yes | 2x |
| 2025-02-19 | CRWD | 113.84 (2025-02-18) | 77.21 (2025-03-10) | 32% | third | 2025-04-11, 94.47 | 5.3% | 2025-05-23, 113.90 | peak | +20.6% |  | 1x |
| 2025-02-19 | NTRA | 177.00 (2025-02-05) | 132.23 (2025-04-08) | 25% | third | 2025-04-14, 148.45 | 0.9% | 2025-04-21, 142.23 | stop | -4.2% |  | 1x |
| 2025-02-19 | PLTR | 124.62 (2025-02-18) | 74.01 (2025-04-04) | 41% | third | 2025-04-15, 98.40 | 7.6% | 2025-04-21, 90.80 | stop | -7.7% | yes | 2x |
| 2025-02-19 | ZS | 242.49 (2024-02-27) | 174.67 (2025-04-04) | 28% | third | 2025-04-15, 204.64 | 3.6% | 2025-04-21, 193.70 | stop | -5.3% | yes | 2x |
| 2025-02-19 | RBLX | 75.47 (2025-02-05) | 51.22 (2025-04-08) | 32% | third | 2025-04-21, 59.91 | 1.0% | 2025-05-13, 77.02 | peak | +28.6% |  | 1x |
| 2025-02-19 | GRAB | 5.67 (2024-11-21) | 3.48 (2025-04-07) | 39% | third | 2025-04-23, 4.38 | 3.9% | 2025-09-12, 6.00 | peak | +37.0% |  | 1x |
| 2025-02-19 | 9961.HK | 75.32 (2024-12-12) | 52.75 (2025-04-07) | 30% | db | 2025-04-23, 58.70 | 6.1% | 2025-09-16, 76.80 | peak | +30.8% |  | 1x |
| 2025-02-19 | TEAM | 322.94 (2025-02-10) | 183.84 (2025-04-08) | 43% | db | 2025-04-24, 225.08 | 14.3% | 2025-06-20, 189.53 | stop | -15.8% |  | 1x |
| 2025-02-19 | WDAY | 307.21 (2024-02-26) | 210.47 (2025-04-08) | 31% | db | 2025-04-24, 236.87 | 9.6% | 2025-08-11, 213.69 | stop | -9.8% |  | 1x |
| 2025-02-19 | NOW | 234.08 (2025-01-28) | 144.33 (2025-04-04) | 38% | db | 2025-04-24, 187.71 | 19.5% | 2026-01-02, 147.45 | stop | -21.4% |  | 1x |
| 2025-02-19 | SHOP.TO | 129.33 (2025-02-18) | 77.15 (2025-04-08) | 40% | third | 2025-04-25, 97.18 | 2.7% | 2025-05-06, 93.50 | stop | -3.8% |  | 1x |
| 2025-02-19 | ALNY | 300.55 (2024-10-16) | 224.32 (2025-04-08) | 25% | db | 2025-04-25, 251.56 | 10.0% | 2025-05-30, 304.56 | peak | +21.1% |  | 1x |
| 2025-02-19 | NVDA | 148.80 (2025-01-06) | 93.92 (2025-04-04) | 37% | db | 2025-04-25, 110.55 | 12.7% | 2025-06-25, 153.69 | peak | +39.0% | yes | 2x |
| 2025-02-19 | SOFI | 18.03 (2025-01-23) | 9.50 (2025-04-08) | 47% | third | 2025-04-28, 13.20 | 6.5% | 2025-06-30, 18.21 | peak | +38.0% |  | 1x |
| 2025-02-19 | FIX | 547.07 (2025-01-22) | 295.15 (2025-04-04) | 46% | third | 2025-04-28, 392.59 | 3.4% | 2025-07-17, 548.51 | peak | +39.7% |  | 1x |
| 2025-02-19 | RDDT | 225.23 (2025-02-07) | 86.91 (2025-04-04) | 61% | db | 2025-04-29, 122.14 | 27.2% | 2025-08-13, 234.77 | peak | +92.2% |  | 1x |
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

## 5. Named compounders: when did the system first flag them?

| Ticker | Obvious from | First month-end in score top quintile | First score top quintile ∩ buy state | Price gain from that flag to the later high |
|---|---:|---|---|---:|
| NVDA | 2016 | 2014-11-30 | 2014-11-30 | +47558% |
| AMD | 2018 | 2018-02-28 | 2018-07-31 | +3443% |
| AVGO | 2016 | 2011-12-30 | 2013-05-31 | +17384% |
| ANET | 2017 | 2015-03-31 | 2015-08-31 | +4921% |
| NFLX | 2015 | 2011-12-30 | 2013-10-31 | +2807% |
| TSLA | 2020 | 2014-05-30 | 2014-06-30 | +2961% |
| SMCI | 2023 | 2014-04-30 | 2014-05-30 | +5426% |
| PLTR | 2024 | 2021-10-31 | 2023-05-31 | +1347% |
| CRDO | 2025 | 2025-03-31 | 2025-06-30 | +227% |
| ALAB | 2025 | 2025-01-31 | 2025-07-31 | +253% |
| MU | 2025 | 2014-01-31 | 2014-01-31 | +5301% |
| SNDK | 2026 | 2026-05-31 | 2026-05-31 | +38% |
| NOW | 2016 | 2015-08-31 | 2015-11-30 | +1245% |
| CRWD | 2020 | 2020-06-30 | 2020-06-30 | +1012% |
| DDOG | 2020 | 2020-07-31 | 2020-09-30 | +187% |
| AXON | 2021 | 2012-11-30 | 2012-11-30 | +10444% |
| FICO | 2021 | 2016-07-31 | 2016-07-31 | +1782% |
| APP | 2024 | 2023-11-30 | 2024-02-29 | +1128% |
| VRT | 2023 | 2023-10-31 | 2023-10-31 | +861% |
| FIX | 2023 | 2015-10-30 | 2015-10-30 | +6833% |
| PWR | 2022 | 2012-05-31 | 2012-05-31 | +3446% |
| CLS.TO | 2024 | 2024-04-30 | 2024-04-30 | +982% |
| SHOP.TO | 2017 | 2016-03-31 | 2018-02-28 | +1191% |
| MELI | 2017 | 2011-12-30 | 2012-03-30 | +2643% |
| LLY | 2023 | 2020-05-31 | 2020-05-31 | +911% |
| ASML | 2017 | not in universe/prices | | |
| 2330.TW | 2020 | not in universe/prices | | |
| RHM.DE | 2023 | no fundamentals | – |  |
| SAP | 2024 | not in universe/prices | | |
| HOOD | 2025 | 2024-08-30 | 2025-02-28 | +204% |
| CVNA | 2024 | 2021-08-31 | 2021-08-31 | +46% |
| RDDT | 2025 | 2025-01-31 | 2025-12-31 | +13% |
| NET | 2020 | 2020-06-30 | 2020-09-30 | +916% |
| TTD | 2019 | not in universe/prices | | |
| ENPH | 2020 | not in universe/prices | | |
| CELH | 2023 | not in universe/prices | | |
| DECK | 2023 | not in universe/prices | | |
| ORLY | 2015 | 2012-03-30 | 2012-03-30 | +1670% |
| MA | 2015 | 2011-12-30 | 2011-12-30 | +1903% |
| ADBE | 2016 | 2012-01-31 | 2012-01-31 | +2124% |
| ISRG | 2018 | 2011-12-30 | 2011-12-30 | +1087% |
| MSFT | 2016 | 2013-10-31 | 2013-10-31 | +1818% |

## 6. Data coverage

- FMP symbols requested: 700; with income statements: 693; with ≥ 40 quarters (10y): 618; median first quarter: 1997-03-31; median earnings rows: 116
- Tickers with usable quarters: 694; median quarters per ticker: 118; earliest usable quarter overall: 1985-06-30

## Caveats

- Universe = today's MSCI World + EM members: delisted and demoted names are missing, which flatters absolute returns of every strategy and the index alike; relative comparisons (deciles, flags vs. non-flags, score vs. current gates) are less affected.
- Fundamentals cover US-listed names and ADR-mapped APAC names only; non-US names enter the technical and peak analyses but are 'no fundamentals' in the score tables.
- Estimate revisions (15 of 100 weight) cannot be reconstructed historically; weights are renormalised over the available sub-scores. Moat is approximated by the margin/ROIC sub-scores, no LLM in the backtest.
- Monthly rebalance at month-end closes, equal weight, no costs, no slippage; 1-month holding for portfolios.
