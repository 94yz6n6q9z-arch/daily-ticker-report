# Panel analysis — actions, weights, exclusions, circuit breaker

Panel: 1830 tickers × 180 month-ends (2011-12-30 → 2026-11-30); 61944 scored month-rows. Same caveats as summary.md: today's universe (survivorship), no costs, US fundamentals only, monthly granularity.


## A. Actions — what each entry trigger delivered

Event study: a 'new' state = the name was not in a buy state at the previous month-end. Forward returns are 12-month buy-and-hold from the month-end, excess over the S&P 500; no exit rule applied here (see the event-driven portfolios below for that).


**Score top decile**

| Entry / state | n | 12M excess mean | 12M excess median | 12M beat S&P | P(+50%) | P(+100%) | P(-30%) | 3M excess mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Breakout (new) | 129 | +13.5% | +6.7% | 59% | 19% | 5% | 7% | +0.6% |
| Pullback-buy (new) | 2 | +9.2% | +9.2% | 50% | 0% | 0% | 0% | -3.4% |
| Ignition (new) | 0 |  |  |  |  |  |  |  |
| Confirmed trend (entry from non-buy) | 414 | +11.2% | +6.2% | 58% | 16% | 4% | 5% | +3.4% |
| Any new buy state | 545 | +11.8% | +6.2% | 58% | 16% | 4% | 6% | +2.7% |
| Confirmed trend (persisting) | 1688 | +14.1% | +7.0% | 60% | 18% | 5% | 7% | +2.7% |
| Breakout (any, incl. persisting) | 297 | +11.3% | +3.6% | 56% | 16% | 5% | 7% | +0.0% |
| Any buy state (any month) | 2418 | +13.3% | +6.5% | 59% | 17% | 5% | 6% | +2.5% |
| Base | 1008 | +10.8% | +6.9% | 62% | 15% | 3% | 5% | +3.0% |
| Caution | 853 | +13.3% | +7.9% | 60% | 21% | 4% | 6% | +3.2% |
| Exit | 1299 | +9.7% | +3.9% | 56% | 18% | 4% | 7% | +2.7% |

**Score top quintile**

| Entry / state | n | 12M excess mean | 12M excess median | 12M beat S&P | P(+50%) | P(+100%) | P(-30%) | 3M excess mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Breakout (new) | 267 | +8.9% | +2.4% | 55% | 17% | 4% | 7% | +0.5% |
| Pullback-buy (new) | 3 | +8.0% | +5.7% | 67% | 0% | 0% | 0% | +0.1% |
| Ignition (new) | 2 | -23.8% | -23.8% | 50% | 0% | 0% | 50% | -0.4% |
| Confirmed trend (entry from non-buy) | 855 | +9.0% | +4.0% | 57% | 13% | 3% | 5% | +2.2% |
| Any new buy state | 1127 | +8.9% | +4.0% | 56% | 14% | 3% | 5% | +1.8% |
| Confirmed trend (persisting) | 3234 | +11.1% | +5.8% | 59% | 15% | 4% | 6% | +2.1% |
| Breakout (any, incl. persisting) | 586 | +9.1% | +2.8% | 56% | 15% | 4% | 6% | +0.1% |
| Any buy state (any month) | 4710 | +10.5% | +5.0% | 58% | 15% | 4% | 5% | +1.9% |
| Base | 2224 | +8.1% | +3.9% | 58% | 13% | 2% | 5% | +2.0% |
| Caution | 1756 | +9.1% | +5.3% | 57% | 16% | 3% | 6% | +2.0% |
| Exit | 2672 | +10.2% | +4.7% | 58% | 18% | 4% | 7% | +2.6% |

**Any score (all scored)**

| Entry / state | n | 12M excess mean | 12M excess median | 12M beat S&P | P(+50%) | P(+100%) | P(-30%) | 3M excess mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Breakout (new) | 1190 | +6.1% | +1.7% | 53% | 11% | 2% | 3% | +1.2% |
| Pullback-buy (new) | 28 | -5.3% | -6.7% | 43% | 7% | 0% | 7% | -5.6% |
| Ignition (new) | 3 | -18.7% | -8.4% | 33% | 0% | 0% | 33% | +8.9% |
| Confirmed trend (entry from non-buy) | 4099 | +6.9% | +2.8% | 56% | 10% | 2% | 4% | +1.5% |
| Any new buy state | 5320 | +6.7% | +2.5% | 55% | 10% | 2% | 4% | +1.4% |
| Confirmed trend (persisting) | 11839 | +7.2% | +3.5% | 57% | 10% | 2% | 4% | +1.4% |
| Breakout (any, incl. persisting) | 2124 | +7.5% | +2.7% | 55% | 12% | 3% | 4% | +1.0% |
| Any buy state (any month) | 18170 | +7.1% | +3.2% | 56% | 11% | 2% | 4% | +1.4% |
| Base | 14857 | +4.8% | +2.5% | 55% | 8% | 1% | 3% | +1.2% |
| Caution | 9600 | +5.8% | +2.6% | 54% | 10% | 2% | 4% | +1.2% |
| Exit | 15798 | +9.1% | +4.2% | 57% | 15% | 4% | 5% | +2.3% |

**All tickers**

| Entry / state | n | 12M excess mean | 12M excess median | 12M beat S&P | P(+50%) | P(+100%) | P(-30%) | 3M excess mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Breakout (new) | 5879 | +6.0% | +1.3% | 52% | 11% | 3% | 3% | +1.4% |
| Pullback-buy (new) | 300 | +5.6% | -3.1% | 47% | 14% | 4% | 5% | +0.4% |
| Ignition (new) | 33 | +6.7% | -6.9% | 39% | 12% | 6% | 12% | +3.5% |
| Confirmed trend (entry from non-buy) | 17242 | +6.4% | +1.2% | 52% | 11% | 3% | 4% | +1.5% |
| Any new buy state | 23454 | +6.3% | +1.2% | 52% | 11% | 3% | 4% | +1.4% |
| Confirmed trend (persisting) | 48492 | +7.5% | +2.0% | 53% | 12% | 3% | 4% | +1.6% |
| Breakout (any, incl. persisting) | 10361 | +7.4% | +1.4% | 52% | 13% | 3% | 4% | +1.6% |
| Any buy state (any month) | 77005 | +7.3% | +1.8% | 53% | 12% | 3% | 4% | +1.6% |
| Base | 70449 | +3.5% | +0.5% | 51% | 8% | 2% | 3% | +0.6% |
| Caution | 46754 | +4.0% | -0.1% | 50% | 10% | 2% | 4% | +0.8% |
| Exit | 88462 | +5.3% | +0.1% | 50% | 13% | 3% | 6% | +1.3% |

### A2. Event-driven 'follow the email' portfolios

Enter a name at the month-end its trigger appears (among the names in the universe named), hold it through Base and Confirmed-trend months, exit at the first month-end the exit rule fires; equal weight across open positions; no costs; cash earns 0. 'Trades' are round trips; the win rate is the share of round trips with a positive return.

| Universe | Entry | Exit | CAGR | MaxDD | Sharpe | Calmar | Hit months | Beat S&P months | Avg names | Trades | Win rate | Beat S&P | Avg trade | Median trade | P(trade +50%) | P(trade -30%) | Avg months held |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Score top decile | Any new buy state | Caution or Exit (current) | +18.7% | -33.5% | 0.99 | 0.56 | 67% | 62% | 17.34 | 451 | 52% | 44% | +15.1% | +1.1% | 11% | 2% | 6.93 |
| Score top decile | Any new buy state | Exit only | +16.7% | -33.1% | 0.92 | 0.50 | 64% | 61% | 22.68 | 366 | 55% | 44% | +22.0% | +5.2% | 18% | 3% | 11.03 |
| Score top decile | Any new buy state | TCB L2 (de-risk) | +17.0% | -32.4% | 0.98 | 0.53 | 67% | 59% | 22.29 | 401 | 57% | 49% | +19.2% | +5.5% | 16% | 1% | 9.92 |
| Score top decile | Any new buy state | TCB L3 (sell) | +17.9% | -31.8% | 1.01 | 0.56 | 66% | 62% | 23.15 | 394 | 57% | 49% | +21.1% | +5.4% | 17% | 2% | 10.50 |
| Score top decile | Any new buy state | Caution/Exit or TCB L2 | +18.6% | -35.1% | 0.99 | 0.53 | 66% | 62% | 16.07 | 474 | 52% | 45% | +13.0% | +1.8% | 10% | 1% | 6.10 |
| Score top decile | Any new buy state | Caution/Exit or score leaves top quintile | +18.5% | -34.5% | 0.96 | 0.54 | 66% | 63% | 14.70 | 455 | 52% | 44% | +12.3% | +1.1% | 9% | 2% | 5.81 |
| Score top decile | Any new buy state | Score leaves top quintile only (no tape exit) | +17.3% | -34.6% | 0.95 | 0.50 | 63% | 62% | 28.36 | 262 | 66% | 54% | +45.7% | +12.5% | 23% | 6% | 17.96 |
| Score top decile | Breakout (new) | Caution or Exit (current) | +20.2% | -33.9% | 0.99 | 0.60 | 63% | 59% | 5.42 | 131 | 51% | 41% | +17.7% | +1.7% | 14% | 1% | 7.50 |
| Score top decile | Breakout (new) | Exit only | +16.6% | -38.0% | 0.84 | 0.44 | 61% | 59% | 7.84 | 124 | 55% | 44% | +25.2% | +4.5% | 23% | 3% | 11.36 |
| Score top decile | Breakout (new) | TCB L2 (de-risk) | +14.6% | -30.6% | 0.82 | 0.48 | 62% | 57% | 7.21 | 128 | 52% | 48% | +21.7% | +1.1% | 20% | 3% | 9.98 |
| Score top decile | Breakout (new) | Caution/Exit or TCB L2 | +18.9% | -36.3% | 0.91 | 0.52 | 61% | 56% | 4.87 | 132 | 50% | 42% | +15.6% | -0.0% | 11% | 1% | 6.50 |
| Score top decile | Pullback-buy (new) | Caution or Exit (current) | +0.6% | -15.2% | 0.13 | 0.04 | 3% | 34% | 1.00 | 2 | 50% | 50% | +6.8% | +6.8% | 0% | 0% | 5.00 |
| Score top decile | Pullback-buy (new) | Exit only | -0.4% | -24.4% | -0.00 | -0.01 | 3% | 34% | 1.00 | 2 | 50% | 0% | -2.0% | -2.0% | 0% | 0% | 6.50 |
| Score top decile | Pullback-buy (new) | TCB L2 (de-risk) | -1.2% | -28.3% | -0.17 | -0.04 | 1% | 32% | 1.00 | 2 | 50% | 50% | -6.5% | -6.5% | 0% | 0% | 3.00 |
| Score top decile | Pullback-buy (new) | Caution/Exit or TCB L2 | -0.1% | -15.2% | 0.00 | -0.01 | 1% | 33% | 1.00 | 2 | 50% | 50% | +0.2% | +0.2% | 0% | 0% | 2.50 |
| Score top decile | Breakout or Pullback-buy (new) | Caution or Exit (current) | +20.4% | -34.4% | 1.00 | 0.59 | 63% | 59% | 5.47 | 133 | 51% | 41% | +17.5% | +1.7% | 14% | 1% | 7.46 |
| Score top decile | Breakout or Pullback-buy (new) | Exit only | +16.6% | -38.7% | 0.84 | 0.43 | 61% | 59% | 7.91 | 126 | 55% | 44% | +24.8% | +4.5% | 23% | 3% | 11.28 |
| Score top decile | Breakout or Pullback-buy (new) | TCB L2 (de-risk) | +14.6% | -30.9% | 0.82 | 0.47 | 61% | 57% | 7.25 | 130 | 52% | 48% | +21.3% | +1.1% | 20% | 3% | 9.87 |
| Score top decile | Breakout or Pullback-buy (new) | TCB L3 (sell) | +15.3% | -30.9% | 0.86 | 0.50 | 61% | 55% | 7.79 | 129 | 53% | 50% | +23.4% | +4.5% | 22% | 3% | 10.71 |
| Score top decile | Breakout or Pullback-buy (new) | Caution/Exit or TCB L2 | +18.8% | -36.3% | 0.91 | 0.52 | 61% | 56% | 4.90 | 134 | 50% | 43% | +15.4% | -0.0% | 11% | 1% | 6.44 |
| Score top decile | Breakout or Pullback-buy (new) | Caution/Exit or score leaves top quintile | +21.6% | -35.6% | 1.00 | 0.61 | 61% | 61% | 4.56 | 133 | 50% | 40% | +15.7% | -0.8% | 12% | 1% | 6.19 |
| Score top decile | Breakout or Pullback-buy (new) | Score leaves top quintile only (no tape exit) | +18.0% | -39.4% | 0.94 | 0.46 | 64% | 60% | 11.87 | 104 | 57% | 47% | +66.6% | +4.2% | 24% | 10% | 18.34 |
| Score top decile | Confirmed trend (entry from non-buy) | Caution or Exit (current) | +20.4% | -33.7% | 1.04 | 0.60 | 67% | 61% | 13.39 | 355 | 53% | 46% | +15.3% | +2.1% | 11% | 2% | 6.80 |
| Score top decile | Confirmed trend (entry from non-buy) | Exit only | +17.1% | -33.2% | 0.94 | 0.52 | 66% | 60% | 18.40 | 298 | 56% | 45% | +21.5% | +5.4% | 17% | 2% | 11.01 |
| Score top decile | Confirmed trend (entry from non-buy) | TCB L2 (de-risk) | +17.7% | -32.6% | 0.99 | 0.54 | 65% | 59% | 18.10 | 321 | 60% | 51% | +19.3% | +6.4% | 17% | 1% | 10.07 |
| Score top decile | Confirmed trend (entry from non-buy) | Caution/Exit or TCB L2 | +20.2% | -35.8% | 1.03 | 0.56 | 64% | 58% | 12.37 | 368 | 54% | 47% | +13.1% | +2.9% | 10% | 1% | 6.01 |
| Score top decile | Any buy state (enter whenever in one) | Caution or Exit (current) | +19.9% | -33.7% | 1.04 | 0.59 | 68% | 66% | 22.71 | 580 | 53% | 44% | +16.0% | +2.0% | 12% | 2% | 7.10 |
| Score top decile | Any buy state (enter whenever in one) | Exit only | +17.1% | -34.2% | 0.94 | 0.50 | 66% | 61% | 29.89 | 468 | 57% | 46% | +23.3% | +6.5% | 18% | 2% | 11.50 |
| Score top decile | Any buy state (enter whenever in one) | TCB L2 (de-risk) | +16.8% | -32.6% | 0.98 | 0.52 | 66% | 63% | 29.67 | 563 | 57% | 47% | +18.6% | +3.8% | 15% | 1% | 9.48 |
| Score top decile | Any buy state (enter whenever in one) | Caution/Exit or TCB L2 | +18.4% | -33.2% | 1.00 | 0.55 | 67% | 64% | 21.82 | 663 | 52% | 44% | +13.1% | +1.0% | 10% | 1% | 5.96 |
| Score top quintile | Any new buy state | Caution or Exit (current) | +15.9% | -33.0% | 0.90 | 0.48 | 67% | 64% | 33.06 | 887 | 51% | 41% | +12.0% | +0.3% | 10% | 2% | 6.72 |
| Score top quintile | Any new buy state | Caution/Exit or TCB L2 | +14.4% | -34.1% | 0.85 | 0.42 | 66% | 58% | 30.55 | 931 | 51% | 42% | +9.8% | +0.5% | 8% | 1% | 5.91 |
| Score top quintile | Breakout or Pullback-buy (new) | Caution or Exit (current) | +15.2% | -32.0% | 0.85 | 0.48 | 60% | 57% | 11.15 | 268 | 51% | 43% | +12.9% | +1.1% | 12% | 1% | 7.55 |
| Score top quintile | Breakout or Pullback-buy (new) | Caution/Exit or TCB L2 | +13.8% | -35.1% | 0.79 | 0.39 | 60% | 55% | 9.83 | 269 | 51% | 43% | +11.1% | +0.7% | 10% | 1% | 6.62 |
| Inflection list | Any new buy state | Caution or Exit (current) | +17.2% | -29.5% | 1.01 | 0.58 | 67% | 66% | 63.80 | 1631 | 54% | 44% | +13.0% | +2.1% | 11% | 1% | 7.09 |
| Inflection list | Any new buy state | Caution/Exit or TCB L2 | +15.7% | -31.1% | 0.96 | 0.51 | 63% | 65% | 59.40 | 1685 | 54% | 44% | +11.4% | +1.6% | 10% | 1% | 6.37 |
| Inflection list | Breakout or Pullback-buy (new) | Caution or Exit (current) | +15.4% | -41.2% | 0.89 | 0.37 | 64% | 62% | 19.62 | 456 | 54% | 46% | +13.9% | +2.7% | 13% | 1% | 7.73 |
| Inflection list | Breakout or Pullback-buy (new) | Caution/Exit or TCB L2 | +14.4% | -40.9% | 0.89 | 0.35 | 67% | 60% | 17.85 | 458 | 53% | 45% | +11.8% | +2.2% | 11% | 1% | 6.98 |
| Score top decile | Monthly filter: top decile ∩ buy state (reference) | monthly re-selection | +20.1% | -33.4% | 1.02 | 0.60 | 66% | 60% | 13.98 |  |  |  |  |  |  |  |  |
| Score top decile | Monthly filter: top decile, any state (reference) | monthly re-selection | +20.3% | -34.4% | 1.07 | 0.59 | 67% | 67% | 32.94 |  |  |  |  |  |  |  |  |
|  | S&P 500 |  | +8.5% | -24.6% | 0.67 | 0.34 | 67% | 0% |  |  |  |  |  |  |  |  |  |

## B. Weights — is 20/15/15/10/15/10 the right vector?

Portfolio evaluated: score top decile ∩ buy state (the email rule), monthly, equal weight, 180 months. 300 random Dirichlet weight vectors plus 14 structured ones; estimate revisions are not in the backtest, so the six available sub-scores are re-normalised. North Star = average percentile rank of CAGR, max drawdown and the per-pick 12-month beat rate. Walk-forward: half A = before 2019-06-30, half B = after.

**Current weights:** CAGR +19.8%, max DD -33.4%, Sharpe 1.01, per-pick beat 59%, P(+50%) 17%, P(−30%) 6%. Among the random vectors the current one sits at the 77th percentile on CAGR, 89th on drawdown (higher = shallower), 86th on beat rate; North Star rank 7 of 314.

Range across all vectors: CAGR +12.9% … +24.8%; max DD -49.0% … -29.9%; beat rate 55% … 60%.


**Structured vectors** (weights shown as shares of 100):

| name | CAGR | MaxDD | Sharpe | 12M beat S&P | P(+50%) | P(-30%) | CAGR_A | CAGR_B | MaxDD_A | MaxDD_B | North Star | w_growth_level | w_growth_durability | w_profitability | w_returns_on_capital | w_earnings_quality | w_balance_sheet |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Current (20/15/15/10/15/10) | +19.8% | -33.4% | 1.01 | 59% | 17% | 6% | +14.9% | +24.9% | -33.4% | -23.8% | 0.84 | 24% | 18% | 18% | 12% | 18% | 12% |
| Only growth_durability | +21.2% | -34.3% | 0.92 | 58% | 21% | 9% | +19.1% | +23.4% | -34.3% | -30.2% | 0.75 | 0% | 100% | 0% | 0% | 0% | 0% |
| Current, growth doubled | +20.0% | -35.0% | 0.95 | 58% | 19% | 8% | +14.8% | +25.4% | -35.0% | -27.9% | 0.65 | 33% | 25% | 12% | 8% | 12% | 8% |
| Current, quality doubled | +17.9% | -33.7% | 0.99 | 58% | 15% | 5% | +14.3% | +21.7% | -33.7% | -21.7% | 0.61 | 17% | 12% | 25% | 17% | 12% | 17% |
| Growth only (level+durability) | +24.1% | -36.3% | 0.99 | 58% | 22% | 10% | +21.0% | +27.2% | -36.3% | -33.0% | 0.60 | 50% | 50% | 0% | 0% | 0% | 0% |
| Equal weights | +17.0% | -34.8% | 0.93 | 59% | 15% | 5% | +12.4% | +21.8% | -34.8% | -21.0% | 0.55 | 17% | 17% | 17% | 17% | 17% | 17% |
| Growth + earnings quality | +23.1% | -43.9% | 0.93 | 58% | 21% | 8% | +19.0% | +27.3% | -34.3% | -43.9% | 0.49 | 33% | 33% | 0% | 0% | 33% | 0% |
| Only earnings_quality | +17.6% | -39.2% | 0.95 | 59% | 16% | 5% | +13.4% | +22.0% | -39.2% | -28.6% | 0.47 | 0% | 0% | 0% | 0% | 100% | 0% |
| Current without earnings quality | +18.8% | -35.8% | 0.95 | 58% | 15% | 6% | +13.2% | +24.6% | -35.8% | -28.9% | 0.45 | 29% | 21% | 21% | 14% | 0% | 14% |
| Only balance_sheet | +13.6% | -35.0% | 0.85 | 59% | 12% | 3% | +12.3% | +14.9% | -32.2% | -26.5% | 0.44 | 0% | 0% | 0% | 0% | 0% | 100% |
| Quality only (profit+ROIC+balance) | +15.0% | -31.5% | 0.95 | 55% | 9% | 3% | +10.3% | +19.9% | -31.5% | -20.8% | 0.37 | 0% | 0% | 33% | 33% | 0% | 33% |
| Only profitability | +14.9% | -30.8% | 0.87 | 55% | 11% | 5% | +14.1% | +15.7% | -30.8% | -29.0% | 0.37 | 0% | 0% | 100% | 0% | 0% | 0% |
| Only growth_level | +20.6% | -49.0% | 0.87 | 57% | 21% | 9% | +16.8% | +24.7% | -34.3% | -49.0% | 0.34 | 100% | 0% | 0% | 0% | 0% | 0% |
| Only returns_on_capital | +14.2% | -36.1% | 0.90 | 56% | 8% | 3% | +11.3% | +17.1% | -33.5% | -22.8% | 0.14 | 0% | 0% | 0% | 100% | 0% | 0% |

**Top 10 by North Star (all vectors):**

| name | CAGR | MaxDD | Sharpe | 12M beat S&P | P(+50%) | P(-30%) | CAGR_A | CAGR_B | MaxDD_A | MaxDD_B | North Star | w_growth_level | w_growth_durability | w_profitability | w_returns_on_capital | w_earnings_quality | w_balance_sheet |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random 70 | +21.0% | -33.7% | 1.01 | 59% | 18% | 6% | +16.5% | +25.6% | -33.7% | -28.0% | 0.89 | 34% | 11% | 7% | 11% | 23% | 13% |
| random 223 | +20.2% | -33.9% | 0.95 | 60% | 18% | 6% | +14.7% | +26.0% | -33.9% | -27.3% | 0.88 | 33% | 15% | 7% | 1% | 21% | 23% |
| random 45 | +20.0% | -33.1% | 1.01 | 59% | 18% | 6% | +15.0% | +25.1% | -33.1% | -23.2% | 0.87 | 28% | 16% | 8% | 14% | 27% | 7% |
| random 267 | +19.3% | -33.3% | 0.97 | 60% | 18% | 6% | +15.4% | +23.4% | -33.3% | -26.2% | 0.86 | 25% | 19% | 16% | 5% | 20% | 15% |
| random 137 | +19.6% | -33.2% | 0.95 | 59% | 17% | 6% | +15.8% | +23.5% | -33.2% | -28.2% | 0.85 | 43% | 5% | 13% | 1% | 10% | 28% |
| random 3 | +20.8% | -34.0% | 1.03 | 59% | 17% | 6% | +14.4% | +27.4% | -34.0% | -21.0% | 0.85 | 11% | 13% | 24% | 3% | 40% | 9% |
| Current (20/15/15/10/15/10) | +19.8% | -33.4% | 1.01 | 59% | 17% | 6% | +14.9% | +24.9% | -33.4% | -23.8% | 0.84 | 24% | 18% | 18% | 12% | 18% | 12% |
| random 283 | +20.4% | -34.4% | 1.01 | 59% | 16% | 5% | +15.7% | +25.3% | -34.4% | -26.8% | 0.84 | 1% | 18% | 16% | 0% | 60% | 4% |
| random 176 | +23.8% | -33.9% | 1.05 | 58% | 19% | 7% | +17.9% | +30.0% | -33.9% | -26.9% | 0.83 | 9% | 26% | 8% | 2% | 53% | 2% |
| random 238 | +22.4% | -33.3% | 1.00 | 58% | 20% | 8% | +17.1% | +28.0% | -33.3% | -32.5% | 0.83 | 22% | 33% | 12% | 3% | 26% | 5% |

**Walk-forward check** (optimise on one half, read the other):

| Vector | CAGR half A | CAGR half B | MaxDD half A | MaxDD half B |
|---|---:|---:|---:|---:|
| Best CAGR on half A: Growth only (level+durability) | +21.0% | +27.2% | -36.3% | -33.0% |
| Best CAGR on half B: random 43 | +17.8% | +31.1% | -34.2% | -32.7% |
| Current weights | +14.9% | +24.9% | -33.4% | -23.8% |
| Equal weights | +12.4% | +21.8% | -34.8% | -21.0% |

**Which sub-scores move the outcome** (Spearman correlation of a sub-score's weight with the outcome, across the random vectors; positive = more weight helps):

| Sub-score | vs CAGR | vs MaxDD (shallower) | vs beat rate | vs P(−30%) (fewer) |
|---|---:|---:|---:|---:|
| growth_level | 0.33 | -0.02 | -0.03 | -0.42 |
| growth_durability | 0.47 | -0.08 | 0.05 | -0.56 |
| profitability | 0.07 | 0.32 | -0.47 | -0.11 |
| returns_on_capital | -0.30 | 0.21 | -0.35 | 0.47 |
| earnings_quality | 0.06 | 0.10 | 0.65 | 0.07 |
| balance_sheet | -0.58 | -0.36 | 0.22 | 0.49 |

## C. Exclusions — what the banks, insurers, REITs, energy, utilities and commodity names would have done

Every name with fundamentals was scored a second time with the sector/industry exclusions switched off (size and history gates kept). 'In top decile (no exclusions)' = the excluded names that would have ranked in the top decile.

| Group | Names per month (excluded) | Share of months-rows in top decile | n | 12M excess mean | 12M excess median | 12M beat S&P | P(+50%) | P(-30%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Utilities | 27.90 | 1% | 43 | +0.5% | -8.2% | 47% | 7% | 0% |
| Energy | 20.79 | 11% | 405 | +5.1% | -3.5% | 45% | 15% | 7% |
| Insurance | 20.00 | 6% | 208 | -3.3% | -3.7% | 41% | 2% | 2% |
| REITs / real estate | 19.15 | 6% | 192 | -0.8% | -2.8% | 44% | 0% | 0% |
| Banks | 16.04 | 3% | 85 | +16.1% | +19.4% | 78% | 20% | 1% |
| Metals & mining | 8.04 | 11% | 122 | +9.8% | -0.1% | 49% | 21% | 9% |
| Other excluded industry | 3.37 | 0% | 3 | -42.5% | -42.2% | 0% | 0% | 100% |
| Airlines | 2.00 | 0% | 0 |  |  |  |  |  |
| Tobacco | 2.00 | 1% | 2 | +8.4% | +8.4% | 100% | 0% | 0% |
| Chemicals | 1.46 | 7% | 19 | +24.5% | +27.0% | 100% | 26% | 0% |
| Agricultural inputs | 1.00 | 23% | 33 | -12.2% | -17.7% | 30% | 0% | 3% |
| Included names in the top decile (current rule) |  |  | 5578 | +12.0% | +6.3% | 59% | 18% | 6% |
| All excluded names that would rank top decile | 121.77 | 5% | 1112 | +3.4% | -1.5% | 48% | 11% | 4% |

**Portfolios:**

| Portfolio | CAGR | MaxDD | Sharpe | Hit months | Avg names | Share excluded-group names |
|---|---:|---:|---:|---:|---:|---:|
| Top decile ∩ buy state — exclusions ON (current) | +20.1% | -33.4% | 1.02 | 66% | 13.98 | 0% |
| Top decile ∩ buy state — exclusions OFF | +18.9% | -34.1% | 1.00 | 66% | 18.77 | 13% |
| Top decile, any state — exclusions ON | +20.3% | -34.4% | 1.07 | 67% | 32.94 | 0% |
| Top decile, any state — exclusions OFF | +18.8% | -33.7% | 1.05 | 68% | 45.09 | 14% |

## D. Circuit breaker — Raul's Tape Circuit Breaker (TCB-lite) as exit and as regime filter

TCB-lite per stock: shock (≤ −8% / −3σ day in 15 sessions), drawdown ≤ −20% from the 250-day high, distribution (≥4 heavy-volume down days in 20), trend break (close < SMA50, SMA50 falling, SMA20 < SMA50); L2 = three components or shock+drawdown or ≤ −30%; L3 = L2 with trend break or stop-out; ratchets up, resets after 10 closes above SMA50 inside −15%. BREAKING and Distribution v2 are not replicated.

**Monthly re-selection with the breaker as an extra filter:**

| Portfolio | CAGR | MaxDD | Sharpe | Calmar | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Top decile ∩ buy state (current) | +20.1% | -33.4% | 1.02 | 0.60 | 66% | 13.98 |
| … and TCB < L2 | +21.4% | -23.5% | 1.09 | 0.91 | 65% | 13.58 |
| … and TCB < L3 | +21.0% | -23.6% | 1.07 | 0.89 | 65% | 13.71 |
| Top decile, not Caution/Exit (hold through Base) | +21.5% | -34.3% | 1.08 | 0.63 | 66% | 19.82 |
| Top decile, TCB < L2 instead of the states | +19.4% | -34.1% | 1.06 | 0.57 | 68% | 22.76 |
| Top decile, TCB < L3 instead of the states | +19.1% | -34.2% | 1.03 | 0.56 | 68% | 23.16 |
| Top decile, not Caution/Exit and TCB < L2 | +20.3% | -35.8% | 1.05 | 0.57 | 67% | 18.51 |

(The position-level comparison — exit on Caution/Exit vs TCB L2 vs TCB L3 vs both — is in table A2 above.)


**Market-level breaker (whole portfolio to cash while the index breaker is on):**

| Portfolio | Regime rule | CAGR | MaxDD | Sharpe | Hit months | Months in cash |
|---|---|---:|---:|---:|---:|---:|
| Top decile ∩ buy state | none | +20.1% | -33.4% | 1.02 | 66% | 0 |
| Top decile ∩ buy state | S&P TCB ≥ L2 → cash | +19.1% | -23.8% | 1.02 | 63% | 6 |
| Top decile ∩ buy state | S&P TCB ≥ L3 → cash | +19.1% | -23.8% | 1.02 | 63% | 6 |
| Top decile ∩ buy state | S&P below 200-DMA → cash | +16.3% | -31.7% | 0.97 | 55% | 28 |
| S&P 500 | none | +8.5% | -24.6% | 0.67 | 67% | 0 |
| S&P 500 | S&P TCB ≥ L2 → cash | +8.4% | -23.9% | 0.70 | 64% | 6 |
| S&P 500 | S&P TCB ≥ L3 → cash | +8.4% | -23.9% | 0.70 | 64% | 6 |
| S&P 500 | S&P below 200-DMA → cash | +6.9% | -28.6% | 0.71 | 57% | 28 |
| Event-driven: new buy state → Caution/Exit | none | +18.7% | -33.5% | 0.99 | 67% | 0 |
| Event-driven: new buy state → Caution/Exit | S&P TCB ≥ L2 → cash | +17.5% | -25.7% | 0.98 | 64% | 6 |
| Event-driven: new buy state → Caution/Exit | S&P TCB ≥ L3 → cash | +17.5% | -25.7% | 0.98 | 64% | 6 |
| Event-driven: new buy state → Caution/Exit | S&P below 200-DMA → cash | +14.3% | -34.4% | 0.91 | 56% | 28 |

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