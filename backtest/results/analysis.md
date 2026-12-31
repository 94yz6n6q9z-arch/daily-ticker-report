# Panel analysis — actions, weights, exclusions, circuit breaker

Panel: 1830 tickers × 180 month-ends (2011-12-30 → 2026-11-30); 61944 scored month-rows. Same caveats as summary.md: today's universe (survivorship), no costs, US fundamentals only, monthly granularity.


## A. Actions — what each entry trigger delivered

Event study: a 'new' state = the name was not in a buy state at the previous month-end. Forward returns are 12-month buy-and-hold from the month-end, excess over the S&P 500; no exit rule applied here (see the event-driven portfolios below for that).


**Score top decile**

| Entry / state | n | 12M excess mean | 12M excess median | 12M beat S&P | P(+50%) | P(+100%) | P(-30%) | 3M excess mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Breakout (new) | 129 | +17.9% | +7.5% | 58% | 29% | 7% | 7% | +0.7% |
| Pullback-buy (new) | 2 | -1.3% | -1.3% | 50% | 0% | 0% | 0% | +0.8% |
| Ignition (new) | 0 |  |  |  |  |  |  |  |
| Confirmed trend (entry from non-buy) | 410 | +12.4% | +7.3% | 57% | 22% | 5% | 6% | +3.2% |
| Any new buy state | 541 | +13.7% | +7.5% | 57% | 24% | 5% | 6% | +2.6% |
| Confirmed trend (persisting) | 1674 | +15.2% | +7.8% | 59% | 22% | 6% | 8% | +3.6% |
| Breakout (any, incl. persisting) | 296 | +13.6% | +6.1% | 54% | 22% | 6% | 7% | +1.1% |
| Any buy state (any month) | 2399 | +14.6% | +7.4% | 58% | 22% | 6% | 7% | +3.3% |
| Base | 1001 | +12.9% | +7.4% | 60% | 21% | 5% | 5% | +3.0% |
| Caution | 840 | +17.8% | +11.8% | 62% | 27% | 7% | 6% | +4.4% |
| Exit | 1260 | +13.8% | +6.2% | 58% | 26% | 6% | 8% | +3.6% |

**Score top quintile**

| Entry / state | n | 12M excess mean | 12M excess median | 12M beat S&P | P(+50%) | P(+100%) | P(-30%) | 3M excess mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Breakout (new) | 267 | +12.2% | +4.8% | 56% | 22% | 5% | 6% | +0.7% |
| Pullback-buy (new) | 3 | +4.8% | +13.6% | 67% | 0% | 0% | 0% | +3.5% |
| Ignition (new) | 2 | -24.8% | -24.8% | 50% | 0% | 0% | 50% | +3.6% |
| Confirmed trend (entry from non-buy) | 845 | +11.1% | +5.3% | 58% | 19% | 4% | 6% | +2.2% |
| Any new buy state | 1117 | +11.3% | +5.3% | 57% | 20% | 4% | 6% | +1.8% |
| Confirmed trend (persisting) | 3200 | +12.7% | +6.1% | 58% | 20% | 5% | 6% | +2.8% |
| Breakout (any, incl. persisting) | 585 | +11.3% | +4.4% | 54% | 20% | 5% | 6% | +0.9% |
| Any buy state (any month) | 4664 | +12.2% | +5.8% | 58% | 20% | 5% | 6% | +2.5% |
| Base | 2212 | +9.9% | +5.4% | 58% | 17% | 4% | 5% | +2.2% |
| Caution | 1737 | +12.6% | +7.5% | 59% | 22% | 5% | 6% | +2.8% |
| Exit | 2591 | +13.8% | +6.6% | 60% | 24% | 6% | 7% | +3.2% |

**Any score (all scored)**

| Entry / state | n | 12M excess mean | 12M excess median | 12M beat S&P | P(+50%) | P(+100%) | P(-30%) | 3M excess mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Breakout (new) | 1182 | +8.1% | +2.4% | 55% | 15% | 3% | 3% | +1.4% |
| Pullback-buy (new) | 27 | -2.9% | -7.5% | 41% | 4% | 4% | 7% | -5.2% |
| Ignition (new) | 3 | -3.8% | +13.1% | 67% | 0% | 0% | 33% | +9.1% |
| Confirmed trend (entry from non-buy) | 4045 | +8.7% | +3.7% | 56% | 14% | 3% | 4% | +1.8% |
| Any new buy state | 5257 | +8.5% | +3.3% | 56% | 14% | 3% | 4% | +1.7% |
| Confirmed trend (persisting) | 11637 | +8.8% | +4.1% | 57% | 14% | 3% | 4% | +1.9% |
| Breakout (any, incl. persisting) | 2099 | +9.4% | +3.8% | 56% | 16% | 4% | 4% | +1.5% |
| Any buy state (any month) | 17887 | +8.8% | +4.0% | 56% | 14% | 4% | 4% | +1.8% |
| Base | 14743 | +5.9% | +3.0% | 55% | 11% | 2% | 3% | +1.5% |
| Caution | 9481 | +7.4% | +2.8% | 55% | 15% | 3% | 4% | +1.7% |
| Exit | 15536 | +11.7% | +5.5% | 58% | 20% | 6% | 5% | +2.7% |

**All tickers**

| Entry / state | n | 12M excess mean | 12M excess median | 12M beat S&P | P(+50%) | P(+100%) | P(-30%) | 3M excess mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Breakout (new) | 5771 | +7.5% | +1.5% | 52% | 15% | 4% | 4% | +1.8% |
| Pullback-buy (new) | 296 | +8.2% | -2.8% | 49% | 19% | 7% | 7% | +0.3% |
| Ignition (new) | 33 | +14.5% | -3.6% | 42% | 15% | 9% | 9% | +4.2% |
| Confirmed trend (entry from non-buy) | 16978 | +8.1% | +1.8% | 53% | 15% | 4% | 5% | +1.9% |
| Any new buy state | 23078 | +8.0% | +1.6% | 52% | 15% | 4% | 4% | +1.8% |
| Confirmed trend (persisting) | 47331 | +8.9% | +2.2% | 53% | 16% | 4% | 5% | +2.1% |
| Breakout (any, incl. persisting) | 10073 | +9.2% | +2.1% | 53% | 16% | 5% | 4% | +2.0% |
| Any buy state (any month) | 75283 | +8.8% | +2.1% | 53% | 16% | 4% | 5% | +2.1% |
| Base | 69915 | +4.3% | +0.5% | 51% | 11% | 2% | 4% | +1.0% |
| Caution | 46225 | +5.3% | +0.2% | 50% | 13% | 3% | 5% | +1.1% |
| Exit | 87602 | +7.0% | +0.3% | 50% | 18% | 5% | 7% | +1.2% |

### A2. Event-driven 'follow the email' portfolios

Enter a name at the month-end its trigger appears (among the names in the universe named), hold it through Base and Confirmed-trend months, exit at the first month-end the exit rule fires; equal weight across open positions; no costs; cash earns 0. 'Trades' are round trips; the win rate is the share of round trips with a positive return.

| Universe | Entry | Exit | CAGR | MaxDD | Sharpe | Calmar | Hit months | Beat S&P months | Avg names | Trades | Win rate | Beat S&P | Avg trade | Median trade | P(trade +50%) | P(trade -30%) | Avg months held |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Score top decile | Any new buy state | Caution or Exit (current) | +24.3% | -23.8% | 1.20 | 1.02 | 64% | 60% | 17.34 | 451 | 50% | 44% | +17.4% | -0.2% | 14% | 2% | 6.93 |
| Score top decile | Any new buy state | Exit only | +22.3% | -26.0% | 1.14 | 0.86 | 64% | 59% | 22.68 | 366 | 54% | 44% | +25.8% | +4.0% | 19% | 3% | 11.03 |
| Score top decile | Any new buy state | TCB L2 (de-risk) | +23.0% | -29.5% | 1.22 | 0.78 | 65% | 58% | 22.29 | 401 | 56% | 50% | +21.9% | +6.7% | 19% | 1% | 9.92 |
| Score top decile | Any new buy state | TCB L3 (sell) | +23.9% | -27.4% | 1.24 | 0.87 | 66% | 61% | 23.15 | 394 | 56% | 49% | +24.5% | +6.8% | 20% | 3% | 10.50 |
| Score top decile | Any new buy state | Caution/Exit or TCB L2 | +24.8% | -25.1% | 1.21 | 0.99 | 63% | 60% | 16.07 | 474 | 49% | 46% | +14.8% | -0.5% | 13% | 1% | 6.10 |
| Score top decile | Any new buy state | Caution/Exit or score leaves top quintile | +24.2% | -28.7% | 1.17 | 0.84 | 66% | 59% | 14.70 | 455 | 50% | 45% | +14.3% | -0.2% | 11% | 2% | 5.81 |
| Score top decile | Any new buy state | Score leaves top quintile only (no tape exit) | +23.9% | -33.8% | 1.19 | 0.71 | 66% | 62% | 28.36 | 262 | 67% | 54% | +70.2% | +16.2% | 27% | 6% | 17.96 |
| Score top decile | Breakout (new) | Caution or Exit (current) | +25.8% | -27.1% | 1.15 | 0.95 | 64% | 61% | 5.42 | 131 | 50% | 48% | +20.5% | +0.7% | 15% | 1% | 7.50 |
| Score top decile | Breakout (new) | Exit only | +21.1% | -30.9% | 1.01 | 0.68 | 61% | 61% | 7.84 | 124 | 55% | 44% | +29.0% | +3.3% | 23% | 2% | 11.36 |
| Score top decile | Breakout (new) | TCB L2 (de-risk) | +19.2% | -28.8% | 0.98 | 0.67 | 59% | 57% | 7.21 | 128 | 50% | 47% | +24.1% | +0.2% | 19% | 2% | 9.98 |
| Score top decile | Breakout (new) | Caution/Exit or TCB L2 | +21.4% | -40.0% | 0.96 | 0.53 | 60% | 56% | 4.87 | 132 | 46% | 46% | +17.5% | -1.1% | 14% | 1% | 6.50 |
| Score top decile | Pullback-buy (new) | Caution or Exit (current) | +1.7% | -15.6% | 0.23 | 0.11 | 3% | 35% | 1.00 | 2 | 50% | 50% | +17.5% | +17.5% | 0% | 0% | 5.00 |
| Score top decile | Pullback-buy (new) | Exit only | -0.2% | -32.1% | 0.04 | -0.01 | 3% | 35% | 1.00 | 2 | 50% | 0% | -0.9% | -0.9% | 0% | 0% | 6.50 |
| Score top decile | Pullback-buy (new) | TCB L2 (de-risk) | -0.9% | -24.0% | -0.13 | -0.04 | 1% | 33% | 1.00 | 2 | 50% | 50% | -4.9% | -4.9% | 0% | 0% | 3.00 |
| Score top decile | Pullback-buy (new) | Caution/Exit or TCB L2 | -0.2% | -15.6% | -0.01 | -0.01 | 1% | 33% | 1.00 | 2 | 50% | 50% | -0.6% | -0.6% | 0% | 0% | 2.50 |
| Score top decile | Breakout or Pullback-buy (new) | Caution or Exit (current) | +26.4% | -27.1% | 1.17 | 0.98 | 64% | 60% | 5.47 | 133 | 50% | 48% | +20.5% | +0.7% | 15% | 1% | 7.46 |
| Score top decile | Breakout or Pullback-buy (new) | Exit only | +21.1% | -30.9% | 1.01 | 0.68 | 61% | 61% | 7.91 | 126 | 55% | 44% | +28.5% | +3.3% | 22% | 2% | 11.28 |
| Score top decile | Breakout or Pullback-buy (new) | TCB L2 (de-risk) | +19.2% | -28.8% | 0.99 | 0.67 | 59% | 57% | 7.25 | 130 | 50% | 47% | +23.7% | +0.2% | 18% | 2% | 9.87 |
| Score top decile | Breakout or Pullback-buy (new) | TCB L3 (sell) | +19.9% | -28.8% | 1.02 | 0.69 | 59% | 59% | 7.79 | 129 | 51% | 47% | +26.0% | +1.2% | 20% | 3% | 10.71 |
| Score top decile | Breakout or Pullback-buy (new) | Caution/Exit or TCB L2 | +21.6% | -40.0% | 0.97 | 0.54 | 60% | 56% | 4.90 | 134 | 46% | 46% | +17.2% | -1.1% | 13% | 1% | 6.44 |
| Score top decile | Breakout or Pullback-buy (new) | Caution/Exit or score leaves top quintile | +28.2% | -27.1% | 1.17 | 1.04 | 64% | 62% | 4.56 | 133 | 50% | 47% | +18.5% | +0.7% | 12% | 1% | 6.19 |
| Score top decile | Breakout or Pullback-buy (new) | Score leaves top quintile only (no tape exit) | +25.3% | -37.9% | 1.21 | 0.67 | 66% | 60% | 11.87 | 104 | 64% | 53% | +102.9% | +11.4% | 29% | 8% | 18.34 |
| Score top decile | Confirmed trend (entry from non-buy) | Caution or Exit (current) | +26.4% | -20.8% | 1.28 | 1.27 | 64% | 59% | 13.39 | 355 | 51% | 44% | +17.4% | +0.4% | 14% | 2% | 6.80 |
| Score top decile | Confirmed trend (entry from non-buy) | Exit only | +23.1% | -24.2% | 1.17 | 0.95 | 63% | 58% | 18.40 | 298 | 53% | 44% | +24.8% | +3.5% | 19% | 3% | 11.01 |
| Score top decile | Confirmed trend (entry from non-buy) | TCB L2 (de-risk) | +23.8% | -28.3% | 1.23 | 0.84 | 67% | 58% | 18.10 | 321 | 57% | 50% | +21.6% | +7.1% | 21% | 1% | 10.07 |
| Score top decile | Confirmed trend (entry from non-buy) | Caution/Exit or TCB L2 | +26.4% | -21.7% | 1.27 | 1.22 | 63% | 57% | 12.37 | 368 | 51% | 45% | +14.6% | +0.4% | 13% | 1% | 6.01 |
| Score top decile | Any buy state (enter whenever in one) | Caution or Exit (current) | +26.0% | -23.3% | 1.28 | 1.12 | 65% | 62% | 22.71 | 580 | 52% | 46% | +18.6% | +0.8% | 14% | 1% | 7.10 |
| Score top decile | Any buy state (enter whenever in one) | Exit only | +23.2% | -28.8% | 1.18 | 0.80 | 66% | 66% | 29.89 | 468 | 57% | 46% | +27.4% | +5.7% | 19% | 2% | 11.50 |
| Score top decile | Any buy state (enter whenever in one) | TCB L2 (de-risk) | +23.0% | -28.3% | 1.24 | 0.81 | 68% | 62% | 29.67 | 563 | 56% | 50% | +21.6% | +5.8% | 18% | 1% | 9.48 |
| Score top decile | Any buy state (enter whenever in one) | Caution/Exit or TCB L2 | +24.4% | -27.6% | 1.23 | 0.89 | 64% | 62% | 21.82 | 663 | 51% | 45% | +15.1% | +0.2% | 12% | 1% | 5.96 |
| Score top quintile | Any new buy state | Caution or Exit (current) | +21.8% | -27.3% | 1.16 | 0.80 | 67% | 62% | 33.06 | 887 | 49% | 42% | +14.7% | -0.5% | 11% | 1% | 6.72 |
| Score top quintile | Any new buy state | Caution/Exit or TCB L2 | +19.9% | -30.3% | 1.11 | 0.66 | 64% | 59% | 30.55 | 931 | 49% | 42% | +11.4% | -0.5% | 10% | 1% | 5.91 |
| Score top quintile | Breakout or Pullback-buy (new) | Caution or Exit (current) | +22.4% | -26.5% | 1.16 | 0.84 | 62% | 62% | 11.15 | 268 | 55% | 46% | +17.3% | +2.7% | 12% | 1% | 7.55 |
| Score top quintile | Breakout or Pullback-buy (new) | Caution/Exit or TCB L2 | +20.8% | -27.7% | 1.07 | 0.75 | 61% | 58% | 9.83 | 269 | 53% | 45% | +14.4% | +1.1% | 11% | 0% | 6.62 |
| Inflection list | Any new buy state | Caution or Exit (current) | +24.1% | -21.7% | 1.33 | 1.11 | 66% | 68% | 63.80 | 1631 | 54% | 43% | +15.8% | +1.5% | 11% | 1% | 7.09 |
| Inflection list | Any new buy state | Caution/Exit or TCB L2 | +21.7% | -22.6% | 1.27 | 0.96 | 64% | 66% | 59.40 | 1685 | 53% | 43% | +13.4% | +1.3% | 10% | 1% | 6.37 |
| Inflection list | Breakout or Pullback-buy (new) | Caution or Exit (current) | +22.3% | -35.3% | 1.17 | 0.63 | 66% | 63% | 19.62 | 456 | 57% | 46% | +17.8% | +3.6% | 13% | 1% | 7.73 |
| Inflection list | Breakout or Pullback-buy (new) | Caution/Exit or TCB L2 | +21.1% | -35.2% | 1.16 | 0.60 | 63% | 63% | 17.85 | 458 | 55% | 46% | +14.8% | +2.8% | 11% | 1% | 6.98 |
| Score top decile | Monthly filter: top decile ∩ buy state (reference) | monthly re-selection | +26.2% | -27.4% | 1.22 | 0.96 | 65% | 59% | 13.98 |  |  |  |  |  |  |  |  |
| Score top decile | Monthly filter: top decile, any state (reference) | monthly re-selection | +26.9% | -31.1% | 1.31 | 0.86 | 68% | 63% | 32.94 |  |  |  |  |  |  |  |  |
|  | S&P 500 |  | +12.4% | -24.8% | 0.91 | 0.50 | 66% | 0% |  |  |  |  |  |  |  |  |  |

## B. Weights — is 20/15/15/10/15/10 the right vector?

Portfolio evaluated: score top decile ∩ buy state (the email rule), monthly, equal weight, 180 months. 300 random Dirichlet weight vectors plus 14 structured ones; estimate revisions are not in the backtest, so the six available sub-scores are re-normalised. North Star = average percentile rank of CAGR, max drawdown and the per-pick 12-month beat rate. Walk-forward: half A = before 2019-06-30, half B = after.

**Current weights:** CAGR +25.8%, max DD -27.4%, Sharpe 1.21, per-pick beat 59%, P(+50%) 23%, P(−30%) 6%. Among the random vectors the current one sits at the 79th percentile on CAGR, 53th on drawdown (higher = shallower), 76th on beat rate; North Star rank 24 of 314.

Range across all vectors: CAGR +16.6% … +34.5%; max DD -50.1% … -19.4%; beat rate 55% … 60%.


**Structured vectors** (weights shown as shares of 100):

| name | CAGR | MaxDD | Sharpe | 12M beat S&P | P(+50%) | P(-30%) | CAGR_A | CAGR_B | MaxDD_A | MaxDD_B | North Star | w_growth_level | w_growth_durability | w_profitability | w_returns_on_capital | w_earnings_quality | w_balance_sheet |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Growth only (level+durability) | +34.5% | -27.0% | 1.25 | 59% | 28% | 10% | +31.6% | +37.5% | -17.9% | -27.0% | 0.83 | 50% | 50% | 0% | 0% | 0% | 0% |
| Only growth_durability | +29.9% | -27.5% | 1.16 | 59% | 27% | 10% | +27.4% | +32.5% | -20.6% | -27.5% | 0.74 | 0% | 100% | 0% | 0% | 0% | 0% |
| Current (20/15/15/10/15/10) | +25.8% | -27.4% | 1.21 | 59% | 23% | 6% | +22.3% | +29.3% | -21.1% | -27.4% | 0.69 | 24% | 18% | 18% | 12% | 18% | 12% |
| Only balance_sheet | +18.8% | -22.5% | 1.12 | 59% | 18% | 4% | +20.7% | +16.9% | -15.4% | -22.5% | 0.63 | 0% | 0% | 0% | 0% | 0% | 100% |
| Equal weights | +21.6% | -24.2% | 1.09 | 59% | 21% | 6% | +18.1% | +25.1% | -21.5% | -24.2% | 0.63 | 17% | 17% | 17% | 17% | 17% | 17% |
| Current, quality doubled | +22.8% | -24.9% | 1.18 | 58% | 20% | 6% | +20.1% | +25.7% | -20.8% | -24.9% | 0.61 | 17% | 12% | 25% | 17% | 12% | 17% |
| Growth + earnings quality | +30.2% | -50.1% | 1.07 | 59% | 26% | 9% | +27.4% | +33.0% | -16.2% | -50.1% | 0.55 | 33% | 33% | 0% | 0% | 33% | 0% |
| Only earnings_quality | +23.6% | -30.5% | 1.16 | 59% | 21% | 5% | +19.7% | +27.7% | -27.3% | -30.5% | 0.51 | 0% | 0% | 0% | 0% | 100% | 0% |
| Current, growth doubled | +26.2% | -36.9% | 1.14 | 59% | 25% | 8% | +22.7% | +29.8% | -22.1% | -36.9% | 0.50 | 33% | 25% | 12% | 8% | 12% | 8% |
| Only growth_level | +32.0% | -37.1% | 1.11 | 58% | 26% | 9% | +29.8% | +34.1% | -25.7% | -37.1% | 0.49 | 100% | 0% | 0% | 0% | 0% | 0% |
| Current without earnings quality | +24.6% | -27.9% | 1.18 | 58% | 21% | 7% | +20.2% | +29.2% | -23.7% | -27.9% | 0.49 | 29% | 21% | 21% | 14% | 0% | 14% |
| Only profitability | +20.3% | -24.0% | 1.12 | 55% | 16% | 5% | +17.6% | +23.0% | -19.3% | -24.0% | 0.36 | 0% | 0% | 100% | 0% | 0% | 0% |
| Only returns_on_capital | +19.4% | -25.0% | 1.17 | 57% | 12% | 3% | +17.4% | +21.4% | -20.5% | -16.9% | 0.33 | 0% | 0% | 0% | 100% | 0% | 0% |
| Quality only (profit+ROIC+balance) | +17.6% | -22.0% | 1.07 | 56% | 14% | 4% | +15.0% | +20.1% | -15.4% | -22.0% | 0.33 | 0% | 0% | 33% | 33% | 0% | 33% |

**Top 10 by North Star (all vectors):**

| name | CAGR | MaxDD | Sharpe | 12M beat S&P | P(+50%) | P(-30%) | CAGR_A | CAGR_B | MaxDD_A | MaxDD_B | North Star | w_growth_level | w_growth_durability | w_profitability | w_returns_on_capital | w_earnings_quality | w_balance_sheet |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Growth only (level+durability) | +34.5% | -27.0% | 1.25 | 59% | 28% | 10% | +31.6% | +37.5% | -17.9% | -27.0% | 0.83 | 50% | 50% | 0% | 0% | 0% | 0% |
| random 3 | +27.3% | -24.5% | 1.17 | 59% | 22% | 6% | +21.5% | +33.4% | -19.0% | -24.5% | 0.80 | 11% | 13% | 24% | 3% | 40% | 9% |
| random 31 | +32.3% | -26.2% | 1.24 | 59% | 27% | 10% | +29.9% | +34.8% | -17.5% | -26.2% | 0.80 | 17% | 77% | 2% | 2% | 1% | 2% |
| random 148 | +22.4% | -21.6% | 1.24 | 59% | 19% | 4% | +18.9% | +26.0% | -21.6% | -19.5% | 0.79 | 20% | 2% | 3% | 36% | 11% | 28% |
| random 299 | +25.5% | -26.0% | 1.18 | 59% | 23% | 7% | +23.0% | +27.9% | -21.3% | -26.0% | 0.76 | 8% | 36% | 3% | 1% | 25% | 28% |
| random 220 | +24.7% | -25.0% | 1.19 | 59% | 22% | 6% | +21.7% | +27.7% | -21.3% | -25.0% | 0.76 | 20% | 21% | 6% | 13% | 24% | 17% |
| random 105 | +26.3% | -24.8% | 1.13 | 59% | 22% | 6% | +21.1% | +31.7% | -20.2% | -24.8% | 0.76 | 8% | 22% | 15% | 3% | 32% | 19% |
| random 44 | +21.6% | -22.2% | 1.19 | 59% | 20% | 4% | +19.9% | +23.4% | -22.2% | -21.3% | 0.76 | 5% | 7% | 1% | 26% | 45% | 15% |
| random 62 | +30.4% | -27.7% | 1.19 | 59% | 26% | 9% | +26.0% | +34.9% | -19.2% | -27.7% | 0.75 | 18% | 52% | 14% | 1% | 7% | 8% |
| Only growth_durability | +29.9% | -27.5% | 1.16 | 59% | 27% | 10% | +27.4% | +32.5% | -20.6% | -27.5% | 0.74 | 0% | 100% | 0% | 0% | 0% | 0% |

**Walk-forward check** (optimise on one half, read the other):

| Vector | CAGR half A | CAGR half B | MaxDD half A | MaxDD half B |
|---|---:|---:|---:|---:|
| Best CAGR on half A: Growth only (level+durability) | +31.6% | +37.5% | -17.9% | -27.0% |
| Best CAGR on half B: Growth only (level+durability) | +31.6% | +37.5% | -17.9% | -27.0% |
| Current weights | +22.3% | +29.3% | -21.1% | -27.4% |
| Equal weights | +18.1% | +25.1% | -21.5% | -24.2% |

**Which sub-scores move the outcome** (Spearman correlation of a sub-score's weight with the outcome, across the random vectors; positive = more weight helps):

| Sub-score | vs CAGR | vs MaxDD (shallower) | vs beat rate | vs P(−30%) (fewer) |
|---|---:|---:|---:|---:|
| growth_level | 0.31 | -0.39 | 0.19 | -0.42 |
| growth_durability | 0.41 | -0.23 | -0.12 | -0.58 |
| profitability | 0.12 | -0.01 | -0.53 | -0.11 |
| returns_on_capital | -0.43 | 0.35 | -0.28 | 0.46 |
| earnings_quality | 0.18 | -0.06 | 0.48 | 0.08 |
| balance_sheet | -0.59 | 0.49 | 0.30 | 0.49 |

## C. Exclusions — what the banks, insurers, REITs, energy, utilities and commodity names would have done

Every name with fundamentals was scored a second time with the sector/industry exclusions switched off (size and history gates kept). 'In top decile (no exclusions)' = the excluded names that would have ranked in the top decile.

| Group | Names per month (excluded) | Share of months-rows in top decile | n | 12M excess mean | 12M excess median | 12M beat S&P | P(+50%) | P(-30%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Utilities | 27.90 | 1% | 43 | +4.5% | -7.1% | 37% | 9% | 2% |
| Energy | 20.79 | 11% | 403 | +4.9% | -2.4% | 47% | 19% | 11% |
| Insurance | 20.00 | 6% | 207 | -4.6% | -3.7% | 44% | 4% | 2% |
| REITs / real estate | 19.15 | 6% | 192 | -0.3% | -1.8% | 46% | 2% | 1% |
| Banks | 16.04 | 3% | 83 | +20.5% | +23.8% | 75% | 36% | 0% |
| Metals & mining | 8.04 | 11% | 117 | +6.5% | -1.5% | 48% | 22% | 10% |
| Other excluded industry | 3.37 | 0% | 3 | -41.6% | -43.2% | 0% | 0% | 100% |
| Airlines | 2.00 | 0% | 0 |  |  |  |  |  |
| Tobacco | 2.00 | 1% | 2 | +1.7% | +1.7% | 50% | 0% | 0% |
| Chemicals | 1.46 | 7% | 19 | +29.6% | +30.8% | 100% | 42% | 0% |
| Agricultural inputs | 1.00 | 23% | 32 | -15.6% | -19.8% | 19% | 0% | 3% |
| Included names in the top decile (current rule) |  |  | 5500 | +14.6% | +7.7% | 59% | 23% | 7% |
| All excluded names that would rank top decile | 121.77 | 5% | 1101 | +3.2% | -1.4% | 48% | 14% | 6% |

**Portfolios:**

| Portfolio | CAGR | MaxDD | Sharpe | Hit months | Avg names | Share excluded-group names |
|---|---:|---:|---:|---:|---:|---:|
| Top decile ∩ buy state — exclusions ON (current) | +26.2% | -27.4% | 1.22 | 65% | 13.98 | 0% |
| Top decile ∩ buy state — exclusions OFF | +26.5% | -21.7% | 1.30 | 66% | 18.77 | 13% |
| Top decile, any state — exclusions ON | +26.9% | -31.1% | 1.31 | 68% | 32.94 | 0% |
| Top decile, any state — exclusions OFF | +25.4% | -26.1% | 1.34 | 66% | 45.09 | 14% |

## D. Circuit breaker — Raul's Tape Circuit Breaker (TCB-lite) as exit and as regime filter

TCB-lite per stock: shock (≤ −8% / −3σ day in 15 sessions), drawdown ≤ −20% from the 250-day high, distribution (≥4 heavy-volume down days in 20), trend break (close < SMA50, SMA50 falling, SMA20 < SMA50); L2 = three components or shock+drawdown or ≤ −30%; L3 = L2 with trend break or stop-out; ratchets up, resets after 10 closes above SMA50 inside −15%. BREAKING and Distribution v2 are not replicated.

**Monthly re-selection with the breaker as an extra filter:**

| Portfolio | CAGR | MaxDD | Sharpe | Calmar | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Top decile ∩ buy state (current) | +26.2% | -27.4% | 1.22 | 0.96 | 65% | 13.98 |
| … and TCB < L2 | +26.2% | -26.4% | 1.23 | 0.99 | 64% | 13.58 |
| … and TCB < L3 | +26.2% | -25.2% | 1.22 | 1.04 | 64% | 13.71 |
| Top decile, not Caution/Exit (hold through Base) | +27.8% | -25.8% | 1.29 | 1.08 | 67% | 19.82 |
| Top decile, TCB < L2 instead of the states | +25.4% | -31.6% | 1.27 | 0.81 | 67% | 22.76 |
| Top decile, TCB < L3 instead of the states | +25.6% | -32.1% | 1.27 | 0.80 | 68% | 23.16 |
| Top decile, not Caution/Exit and TCB < L2 | +25.5% | -25.6% | 1.24 | 0.99 | 66% | 18.51 |

(The position-level comparison — exit on Caution/Exit vs TCB L2 vs TCB L3 vs both — is in table A2 above.)


**Market-level breaker (whole portfolio to cash while the index breaker is on):**

| Portfolio | Regime rule | CAGR | MaxDD | Sharpe | Hit months | Months in cash |
|---|---|---:|---:|---:|---:|---:|
| Top decile ∩ buy state | none | +26.2% | -27.4% | 1.22 | 65% | 0 |
| Top decile ∩ buy state | S&P TCB ≥ L2 → cash | +22.4% | -27.4% | 1.11 | 62% | 6 |
| Top decile ∩ buy state | S&P TCB ≥ L3 → cash | +22.4% | -27.4% | 1.11 | 62% | 6 |
| Top decile ∩ buy state | S&P below 200-DMA → cash | +18.9% | -26.6% | 1.04 | 55% | 28 |
| S&P 500 | none | +12.4% | -24.8% | 0.91 | 66% | 0 |
| S&P 500 | S&P TCB ≥ L2 → cash | +10.7% | -24.8% | 0.85 | 63% | 6 |
| S&P 500 | S&P TCB ≥ L3 → cash | +10.7% | -24.8% | 0.85 | 63% | 6 |
| S&P 500 | S&P below 200-DMA → cash | +8.5% | -23.3% | 0.83 | 56% | 28 |
| Event-driven: new buy state → Caution/Exit | none | +24.3% | -23.8% | 1.20 | 64% | 0 |
| Event-driven: new buy state → Caution/Exit | S&P TCB ≥ L2 → cash | +20.6% | -23.8% | 1.10 | 61% | 6 |
| Event-driven: new buy state → Caution/Exit | S&P TCB ≥ L3 → cash | +20.6% | -23.8% | 1.10 | 61% | 6 |
| Event-driven: new buy state → Caution/Exit | S&P below 200-DMA → cash | +16.4% | -26.3% | 1.01 | 54% | 28 |

**Where the two systems agree** (share of month-rows in each of our states by TCB level):

| State | L0 | L1 | L2 | L3 |
|---|---:|---:|---:|---:|
| Exit | 5% | 23% | 1% | 71% |
| Caution | 39% | 40% | 1% | 19% |
| Ignition | 80% | 18% | 0% | 2% |
| Pullback-buy | 38% | 48% | 4% | 10% |
| Breakout | 91% | 6% | 0% | 3% |
| Confirmed trend | 80% | 17% | 1% | 1% |
| Base | 63% | 28% | 1% | 7% |

## E. Coverage by year

| Year | Tickers with prices | With fundamentals (any status) | Scored | Avg scored per month-end | Avg top decile ∩ buy per month-end |
|---|---:|---:|---:|---:|---:|
| 2011 | 1480 | 409 | 290 | 290.00 | 6.00 |
| 2012 | 1496 | 412 | 293 | 291.17 | 9.67 |
| 2013 | 1515 | 424 | 304 | 298.42 | 14.50 |
| 2014 | 1533 | 431 | 311 | 308.33 | 16.25 |
| 2015 | 1560 | 437 | 316 | 314.58 | 12.58 |
| 2016 | 1595 | 447 | 326 | 322.17 | 9.75 |
| 2017 | 1620 | 454 | 331 | 328.92 | 18.75 |
| 2018 | 1649 | 461 | 338 | 335.00 | 15.33 |
| 2019 | 1680 | 470 | 347 | 341.67 | 10.42 |
| 2020 | 1703 | 482 | 358 | 353.42 | 15.67 |
| 2021 | 1739 | 496 | 369 | 363.00 | 18.42 |
| 2022 | 1777 | 507 | 379 | 374.83 | 5.08 |
| 2023 | 1792 | 510 | 381 | 379.75 | 17.00 |
| 2024 | 1806 | 512 | 383 | 382.17 | 20.67 |
| 2025 | 1820 | 517 | 388 | 386.33 | 15.33 |
| 2026 | 1830 | 521 | 392 | 390.64 | 10.73 |