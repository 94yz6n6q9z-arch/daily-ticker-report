# Panel analysis — actions, weights, exclusions, circuit breaker

Panel: 1796 tickers × 228 month-ends (2007-12-31 → 2026-11-30); 73614 scored month-rows. Same caveats as summary.md: today's universe (survivorship), no costs, US fundamentals only, monthly granularity.


## A. Actions — what each entry trigger delivered

Event study: a 'new' state = the name was not in a buy state at the previous month-end. Forward returns are 12-month buy-and-hold from the month-end, excess over the S&P 500; no exit rule applied here (see the event-driven portfolios below for that).


**Score top decile**

| Entry / state | n | 12M excess mean | 12M excess median | 12M beat S&P | P(+50%) | P(+100%) | P(-30%) | 3M excess mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Breakout (new) | 146 | +13.0% | +6.6% | 57% | 24% | 5% | 8% | -0.8% |
| Pullback-buy (new) | 4 | +9.7% | +13.9% | 75% | 0% | 0% | 0% | -3.5% |
| Ignition (new) | 0 |  |  |  |  |  |  |  |
| Confirmed trend (entry from non-buy) | 474 | +13.5% | +6.8% | 57% | 23% | 5% | 6% | +2.9% |
| Any new buy state | 624 | +13.3% | +7.0% | 57% | 23% | 5% | 6% | +2.0% |
| Confirmed trend (persisting) | 1957 | +16.3% | +9.0% | 60% | 23% | 7% | 8% | +3.9% |
| Breakout (any, incl. persisting) | 338 | +11.1% | +3.9% | 54% | 20% | 5% | 8% | +0.5% |
| Any buy state (any month) | 2801 | +15.1% | +7.7% | 59% | 22% | 6% | 8% | +3.3% |
| Base | 1178 | +12.8% | +7.4% | 61% | 21% | 4% | 5% | +2.8% |
| Caution | 986 | +15.1% | +8.2% | 59% | 24% | 6% | 6% | +3.3% |
| Exit | 1713 | +17.2% | +8.4% | 61% | 26% | 9% | 9% | +4.5% |

**Score top quintile**

| Entry / state | n | 12M excess mean | 12M excess median | 12M beat S&P | P(+50%) | P(+100%) | P(-30%) | 3M excess mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Breakout (new) | 306 | +10.1% | +4.7% | 57% | 19% | 5% | 7% | -0.2% |
| Pullback-buy (new) | 7 | +6.1% | +9.8% | 71% | 0% | 0% | 0% | -0.2% |
| Ignition (new) | 2 | -24.8% | -24.8% | 50% | 0% | 0% | 50% | +3.6% |
| Confirmed trend (entry from non-buy) | 988 | +11.4% | +6.0% | 58% | 19% | 4% | 6% | +2.0% |
| Any new buy state | 1303 | +11.0% | +5.8% | 58% | 19% | 4% | 6% | +1.5% |
| Confirmed trend (persisting) | 3706 | +13.2% | +6.1% | 58% | 20% | 5% | 6% | +3.0% |
| Breakout (any, incl. persisting) | 671 | +9.8% | +3.8% | 55% | 18% | 5% | 7% | +0.6% |
| Any buy state (any month) | 5424 | +12.4% | +5.8% | 58% | 20% | 5% | 7% | +2.5% |
| Base | 2596 | +10.1% | +5.7% | 59% | 17% | 3% | 5% | +2.2% |
| Caution | 2070 | +11.6% | +6.6% | 58% | 20% | 4% | 6% | +2.3% |
| Exit | 3468 | +15.2% | +7.7% | 61% | 24% | 7% | 8% | +3.8% |

**Any score (all scored)**

| Entry / state | n | 12M excess mean | 12M excess median | 12M beat S&P | P(+50%) | P(+100%) | P(-30%) | 3M excess mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Breakout (new) | 1366 | +7.3% | +2.5% | 55% | 13% | 3% | 4% | +1.0% |
| Pullback-buy (new) | 34 | -0.7% | -6.4% | 47% | 3% | 3% | 6% | -5.5% |
| Ignition (new) | 4 | -12.9% | -13.6% | 50% | 0% | 0% | 50% | +1.2% |
| Confirmed trend (entry from non-buy) | 4721 | +8.9% | +4.0% | 57% | 14% | 3% | 4% | +1.7% |
| Any new buy state | 6125 | +8.4% | +3.6% | 56% | 14% | 3% | 4% | +1.5% |
| Confirmed trend (persisting) | 13449 | +9.1% | +4.5% | 57% | 14% | 3% | 4% | +1.9% |
| Breakout (any, incl. persisting) | 2394 | +8.6% | +3.3% | 56% | 15% | 4% | 4% | +1.3% |
| Any buy state (any month) | 20731 | +9.0% | +4.2% | 57% | 14% | 3% | 4% | +1.8% |
| Base | 16879 | +6.0% | +3.2% | 56% | 10% | 2% | 3% | +1.5% |
| Caution | 11270 | +7.3% | +3.2% | 56% | 14% | 3% | 5% | +1.7% |
| Exit | 20545 | +12.3% | +6.1% | 59% | 20% | 6% | 7% | +3.2% |

**All tickers**

| Entry / state | n | 12M excess mean | 12M excess median | 12M beat S&P | P(+50%) | P(+100%) | P(-30%) | 3M excess mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Breakout (new) | 6621 | +6.8% | +1.2% | 52% | 14% | 4% | 5% | +1.5% |
| Pullback-buy (new) | 353 | +7.2% | -0.6% | 50% | 16% | 6% | 7% | +0.2% |
| Ignition (new) | 40 | +13.6% | -2.1% | 45% | 15% | 8% | 12% | +2.9% |
| Confirmed trend (entry from non-buy) | 19922 | +7.9% | +1.8% | 53% | 15% | 4% | 5% | +1.8% |
| Any new buy state | 26936 | +7.6% | +1.6% | 52% | 14% | 4% | 5% | +1.7% |
| Confirmed trend (persisting) | 54823 | +8.6% | +2.3% | 53% | 16% | 4% | 5% | +2.0% |
| Breakout (any, incl. persisting) | 11463 | +8.4% | +1.8% | 53% | 16% | 4% | 5% | +1.8% |
| Any buy state (any month) | 87487 | +8.4% | +2.1% | 53% | 15% | 4% | 6% | +1.9% |
| Base | 80405 | +4.2% | +0.5% | 51% | 11% | 2% | 4% | +0.8% |
| Caution | 54797 | +4.8% | +0.0% | 50% | 12% | 3% | 6% | +1.0% |
| Exit | 116419 | +8.3% | +1.1% | 51% | 18% | 6% | 9% | +1.8% |

### A2. Event-driven 'follow the email' portfolios

Enter a name at the month-end its trigger appears (among the names in the universe named), hold it through Base and Confirmed-trend months, exit at the first month-end the exit rule fires; equal weight across open positions; no costs; cash earns 0. 'Trades' are round trips; the win rate is the share of round trips with a positive return.

| Universe | Entry | Exit | CAGR | MaxDD | Sharpe | Calmar | Hit months | Beat S&P months | Avg names | Trades | Win rate | Beat S&P | Avg trade | Median trade | P(trade +50%) | P(trade -30%) | Avg months held |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Score top decile | Any new buy state | Caution or Exit (current) | +20.7% | -35.6% | 1.01 | 0.58 | 62% | 62% | 16.21 | 516 | 49% | 44% | +17.1% | -0.5% | 13% | 2% | 6.92 |
| Score top decile | Any new buy state | Exit only | +17.3% | -37.9% | 0.90 | 0.46 | 62% | 60% | 21.17 | 423 | 53% | 44% | +24.9% | +3.0% | 18% | 3% | 10.90 |
| Score top decile | Any new buy state | TCB L2 (de-risk) | +19.0% | -39.1% | 0.97 | 0.49 | 61% | 60% | 20.98 | 461 | 54% | 49% | +20.8% | +5.8% | 18% | 2% | 9.89 |
| Score top decile | Any new buy state | TCB L3 (sell) | +19.4% | -39.1% | 1.01 | 0.50 | 63% | 63% | 21.78 | 452 | 54% | 49% | +24.6% | +5.7% | 19% | 4% | 10.49 |
| Score top decile | Any new buy state | Caution/Exit or TCB L2 | +20.8% | -32.9% | 1.02 | 0.63 | 61% | 60% | 15.04 | 542 | 48% | 45% | +14.1% | -0.7% | 12% | 1% | 6.08 |
| Score top decile | Any new buy state | Caution/Exit or score leaves top quintile | +20.5% | -35.6% | 0.98 | 0.58 | 62% | 61% | 13.90 | 520 | 49% | 44% | +14.4% | -0.5% | 10% | 2% | 5.88 |
| Score top decile | Any new buy state | Score leaves top quintile only (no tape exit) | +20.3% | -53.8% | 0.95 | 0.38 | 63% | 64% | 26.33 | 298 | 68% | 53% | +78.6% | +13.3% | 25% | 6% | 18.65 |
| Score top decile | Breakout (new) | Caution or Exit (current) | +19.0% | -27.1% | 0.94 | 0.70 | 58% | 58% | 5.07 | 148 | 49% | 46% | +17.5% | -0.8% | 12% | 1% | 7.26 |
| Score top decile | Breakout (new) | Exit only | +12.1% | -45.6% | 0.66 | 0.27 | 56% | 57% | 7.19 | 141 | 53% | 43% | +20.2% | +3.0% | 20% | 4% | 10.83 |
| Score top decile | Breakout (new) | TCB L2 (de-risk) | +15.3% | -28.8% | 0.86 | 0.53 | 55% | 56% | 7.11 | 143 | 48% | 45% | +22.1% | -1.4% | 17% | 2% | 10.42 |
| Score top decile | Breakout (new) | Caution/Exit or TCB L2 | +15.7% | -40.0% | 0.79 | 0.39 | 54% | 55% | 4.51 | 149 | 44% | 43% | +14.5% | -1.9% | 11% | 1% | 6.22 |
| Score top decile | Pullback-buy (new) | Caution or Exit (current) | +0.4% | -36.4% | 0.09 | 0.01 | 3% | 37% | 1.07 | 4 | 25% | 25% | +1.5% | -12.2% | 0% | 0% | 4.00 |
| Score top decile | Pullback-buy (new) | Exit only | -1.1% | -36.4% | -0.04 | -0.03 | 4% | 37% | 1.06 | 4 | 25% | 0% | -7.7% | -12.2% | 0% | 0% | 4.75 |
| Score top decile | Pullback-buy (new) | TCB L2 (de-risk) | -1.6% | -42.8% | -0.20 | -0.04 | 2% | 35% | 1.09 | 4 | 25% | 25% | -9.7% | -14.5% | 0% | 0% | 3.00 |
| Score top decile | Pullback-buy (new) | Caution/Exit or TCB L2 | -1.0% | -36.4% | -0.13 | -0.03 | 2% | 36% | 1.10 | 4 | 25% | 25% | -7.6% | -12.2% | 0% | 0% | 2.75 |
| Score top decile | Breakout or Pullback-buy (new) | Caution or Exit (current) | +19.5% | -27.1% | 0.96 | 0.72 | 58% | 59% | 5.14 | 152 | 48% | 45% | +17.1% | -1.0% | 12% | 1% | 7.18 |
| Score top decile | Breakout or Pullback-buy (new) | Exit only | +12.1% | -45.9% | 0.66 | 0.26 | 56% | 57% | 7.28 | 145 | 52% | 41% | +19.4% | +3.0% | 19% | 3% | 10.65 |
| Score top decile | Breakout or Pullback-buy (new) | TCB L2 (de-risk) | +15.3% | -28.8% | 0.86 | 0.53 | 55% | 56% | 7.17 | 147 | 48% | 44% | +21.2% | -1.5% | 17% | 2% | 10.21 |
| Score top decile | Breakout or Pullback-buy (new) | TCB L3 (sell) | +15.4% | -28.8% | 0.87 | 0.53 | 55% | 57% | 7.63 | 146 | 49% | 45% | +23.1% | -1.2% | 18% | 4% | 10.96 |
| Score top decile | Breakout or Pullback-buy (new) | Caution/Exit or TCB L2 | +15.7% | -40.0% | 0.79 | 0.39 | 54% | 56% | 4.57 | 153 | 43% | 42% | +13.9% | -2.0% | 10% | 1% | 6.13 |
| Score top decile | Breakout or Pullback-buy (new) | Caution/Exit or score leaves top quintile | +21.4% | -27.1% | 0.98 | 0.79 | 57% | 60% | 4.35 | 152 | 48% | 43% | +16.5% | -1.0% | 9% | 1% | 6.05 |
| Score top decile | Breakout or Pullback-buy (new) | Score leaves top quintile only (no tape exit) | +19.7% | -37.7% | 1.00 | 0.52 | 62% | 58% | 11.75 | 119 | 64% | 47% | +84.8% | +10.7% | 26% | 8% | 19.26 |
| Score top decile | Confirmed trend (entry from non-buy) | Caution or Exit (current) | +23.8% | -32.9% | 1.12 | 0.72 | 62% | 60% | 12.79 | 408 | 50% | 45% | +17.8% | +0.3% | 14% | 2% | 6.85 |
| Score top decile | Confirmed trend (entry from non-buy) | Exit only | +19.6% | -35.3% | 0.98 | 0.56 | 61% | 62% | 17.49 | 344 | 52% | 44% | +26.3% | +2.1% | 19% | 3% | 11.00 |
| Score top decile | Confirmed trend (entry from non-buy) | TCB L2 (de-risk) | +19.8% | -39.1% | 0.99 | 0.51 | 64% | 61% | 17.59 | 373 | 56% | 51% | +21.5% | +6.3% | 20% | 2% | 10.22 |
| Score top decile | Confirmed trend (entry from non-buy) | Caution/Exit or TCB L2 | +22.9% | -32.9% | 1.09 | 0.70 | 60% | 60% | 11.86 | 424 | 50% | 46% | +14.5% | +0.3% | 13% | 1% | 6.06 |
| Score top decile | Any buy state (enter whenever in one) | Caution or Exit (current) | +21.1% | -43.2% | 1.05 | 0.49 | 63% | 62% | 21.02 | 666 | 51% | 45% | +18.1% | +0.4% | 14% | 2% | 7.05 |
| Score top decile | Any buy state (enter whenever in one) | Exit only | +17.7% | -45.8% | 0.92 | 0.39 | 64% | 60% | 27.49 | 541 | 54% | 45% | +26.2% | +4.1% | 19% | 3% | 11.28 |
| Score top decile | Any buy state (enter whenever in one) | TCB L2 (de-risk) | +18.9% | -43.0% | 1.00 | 0.44 | 65% | 61% | 27.85 | 646 | 54% | 49% | +21.0% | +4.3% | 18% | 2% | 9.52 |
| Score top decile | Any buy state (enter whenever in one) | Caution/Exit or TCB L2 | +20.8% | -39.7% | 1.06 | 0.52 | 63% | 62% | 20.31 | 757 | 49% | 45% | +14.6% | -0.4% | 12% | 1% | 5.96 |
| Score top quintile | Any new buy state | Caution or Exit (current) | +17.7% | -38.7% | 0.95 | 0.46 | 64% | 63% | 31.14 | 1025 | 49% | 42% | +15.0% | -0.5% | 11% | 1% | 6.75 |
| Score top quintile | Any new buy state | Caution/Exit or TCB L2 | +16.1% | -34.1% | 0.91 | 0.47 | 62% | 59% | 28.81 | 1075 | 49% | 43% | +11.5% | -0.5% | 9% | 1% | 5.95 |
| Score top quintile | Breakout or Pullback-buy (new) | Caution or Exit (current) | +19.6% | -26.5% | 1.00 | 0.74 | 57% | 62% | 10.40 | 309 | 54% | 45% | +15.9% | +1.7% | 11% | 1% | 7.38 |
| Score top quintile | Breakout or Pullback-buy (new) | Caution/Exit or TCB L2 | +17.6% | -27.7% | 0.91 | 0.64 | 56% | 59% | 9.23 | 310 | 52% | 43% | +12.8% | +0.7% | 9% | 0% | 6.45 |
| Inflection list | Any new buy state | Caution or Exit (current) | +17.4% | -46.6% | 0.98 | 0.37 | 64% | 67% | 65.87 | 2166 | 51% | 42% | +13.5% | +0.7% | 10% | 1% | 6.88 |
| Inflection list | Any new buy state | Caution/Exit or TCB L2 | +17.3% | -30.9% | 1.05 | 0.56 | 63% | 64% | 62.14 | 2235 | 51% | 43% | +11.6% | +0.5% | 8% | 1% | 6.22 |
| Inflection list | Breakout or Pullback-buy (new) | Caution or Exit (current) | +19.2% | -27.8% | 1.06 | 0.69 | 63% | 64% | 20.16 | 599 | 55% | 45% | +14.9% | +2.9% | 11% | 1% | 7.49 |
| Inflection list | Breakout or Pullback-buy (new) | Caution/Exit or TCB L2 | +17.2% | -26.4% | 1.02 | 0.65 | 61% | 60% | 18.47 | 603 | 54% | 45% | +12.1% | +2.0% | 9% | 1% | 6.70 |
| Score top decile | Monthly filter: top decile ∩ buy state (reference) | monthly re-selection | +21.0% | -50.0% | 0.98 | 0.42 | 63% | 59% | 13.19 |  |  |  |  |  |  |  |  |
| Score top decile | Monthly filter: top decile, any state (reference) | monthly re-selection | +22.3% | -48.6% | 1.05 | 0.46 | 65% | 62% | 31.12 |  |  |  |  |  |  |  |  |
|  | S&P 500 |  | +8.7% | -47.5% | 0.62 | 0.18 | 63% | 0% |  |  |  |  |  |  |  |  |  |

## B. Weights — is 20/15/15/10/15/10 the right vector?

**Rule (Raul, 31 Dec 2026): maximise CAGR subject to max drawdown no worse than -30% — overall and in each half of the sample; lower drawdown preferred.** 300 random weight vectors, 18 structured ones and 180 refinements around the best feasible ones; the event-driven structure is scored for the structured vectors and a shortlist of 67. Weights are level / durability / profitability / ROIC / earnings quality / balance sheet, shares of 100. Estimate revisions are not in the backtest. Half A = before 2017-06-30, half B = after. 228 months.


**Winner under the rule, by structure:**

| Structure | Feasible vectors | Winner | Weights | CAGR | MaxDD | CAGR A / B | MaxDD A / B | Neighbours feasible | Neighbours CAGR mean | Current weights: CAGR | Current weights: MaxDD |
|---|---|---|---|---:|---:|---|---|---:|---:|---:|---:|
| Monthly re-selection (weights only) | 32 of 498 | refined from random 294 #1 | 30/46/12/5/3/4 | +27.5% | -29.4% | +19.5% / +35.9% | -29.4% / -27.9% | 0% | +26.5% | +20.3% | -50.3% |
| Monthly re-selection + market TCB switch | 146 of 498 | refined from Growth only (level+durability) #22 | 48/45/3/0/4/0 | +25.1% | -28.0% | +16.8% / +34.0% | -28.0% / -26.0% | 64% | +23.1% | +18.0% | -31.4% |
| Event-driven email rule (new buy state → Caution/Exit) | 16 of 85 | refined from random 294 #9 | 26/44/18/0/3/10 | +27.8% | -23.9% | +22.6% / +33.2% | -23.6% / -23.9% | 0% | +27.4% | +20.3% | -39.5% |
| Event-driven email rule + market TCB switch | 66 of 85 | refined from Growth only (level+durability) #11 | 45/42/5/0/8/0 | +25.0% | -29.6% | +17.1% / +33.4% | -29.6% / -24.5% | 57% | +23.1% | +17.5% | -24.1% |

_Neighbours = vectors within 20 points of the winner (flat-hill check: a robust optimum has feasible neighbours with similar CAGR)._


Range across all vectors (monthly, weights only): CAGR +14.0% … +29.4%; max DD -62.9% … -23.7%. Current weights sit at the 62th percentile on CAGR and the 20th on drawdown among the random vectors.


**Monthly re-selection (weights only) — top 8 by CAGR among vectors that respect the cap:**

| name | CAGR | MaxDD | CAGR_A | CAGR_B | MaxDD_A | MaxDD_B | 12M beat S&P | P(-30%) | w_growth_level | w_growth_durability | w_profitability | w_returns_on_capital | w_earnings_quality | w_balance_sheet |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| refined from random 294 #1 | +27.5% | -29.4% | +19.5% | +35.9% | -29.4% | -27.9% | 59% | 10% | 30% | 46% | 12% | 5% | 3% | 4% |
| refined from Only growth_durability #26 | +26.4% | -28.7% | +20.0% | +33.2% | -28.7% | -22.7% | 59% | 10% | 4% | 85% | 4% | 2% | 0% | 5% |
| refined from Only growth_durability #3 | +26.2% | -28.7% | +20.4% | +32.4% | -28.7% | -23.3% | 59% | 10% | 2% | 89% | 4% | 1% | 0% | 5% |
| refined from random 111 #8 | +21.7% | -27.7% | +17.9% | +25.6% | -27.7% | -27.5% | 59% | 7% | 34% | 21% | 0% | 15% | 7% | 23% |
| refined from random 111 #2 | +20.9% | -27.7% | +18.1% | +23.8% | -27.7% | -27.0% | 60% | 7% | 30% | 21% | 4% | 11% | 8% | 27% |
| refined from random 111 #17 | +20.9% | -29.6% | +17.2% | +24.7% | -29.6% | -26.2% | 60% | 7% | 33% | 12% | 6% | 8% | 14% | 28% |
| refined from random 111 #20 | +20.9% | -28.2% | +17.0% | +24.9% | -27.7% | -28.2% | 60% | 8% | 35% | 22% | 1% | 12% | 7% | 23% |
| refined from random 111 #10 | +20.7% | -29.5% | +16.5% | +25.1% | -28.3% | -29.5% | 60% | 7% | 37% | 14% | 3% | 15% | 11% | 21% |

**Monthly re-selection + market TCB switch — top 8 by CAGR among vectors that respect the cap:**

| name | CAGR_brk | MaxDD_brk | CAGR_A_brk | CAGR_B_brk | MaxDD_A_brk | MaxDD_B_brk | 12M beat S&P | P(-30%) | w_growth_level | w_growth_durability | w_profitability | w_returns_on_capital | w_earnings_quality | w_balance_sheet |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| refined from Growth only (level+durability) #22 | +25.1% | -28.0% | +16.8% | +34.0% | -28.0% | -26.0% | 59% | 11% | 48% | 45% | 3% | 0% | 4% | 0% |
| refined from Growth only (level+durability) #8 | +24.9% | -29.3% | +17.8% | +32.4% | -29.2% | -29.3% | 59% | 11% | 45% | 46% | 0% | 0% | 5% | 5% |
| refined from Growth only (level+durability) #30 | +24.3% | -27.6% | +17.3% | +31.6% | -25.7% | -27.6% | 59% | 11% | 39% | 57% | 1% | 0% | 2% | 0% |
| refined from Growth only (level+durability) #19 | +24.2% | -28.0% | +15.3% | +33.8% | -28.0% | -25.6% | 59% | 11% | 52% | 44% | 0% | 0% | 3% | 0% |
| refined from Growth only (level+durability) #17 | +24.2% | -29.0% | +15.9% | +33.0% | -29.0% | -26.4% | 59% | 11% | 50% | 46% | 0% | 0% | 4% | 0% |
| refined from random 294 #12 | +23.9% | -29.5% | +17.6% | +30.6% | -27.6% | -29.5% | 59% | 10% | 30% | 46% | 17% | 0% | 7% | 0% |
| refined from random 294 #23 | +23.9% | -27.6% | +16.6% | +31.6% | -27.6% | -27.0% | 59% | 11% | 34% | 57% | 5% | 0% | 4% | 0% |
| refined from random 294 #3 | +23.9% | -29.4% | +16.2% | +32.1% | -29.4% | -27.5% | 59% | 10% | 35% | 47% | 6% | 0% | 5% | 6% |

**Event-driven email rule (new buy state → Caution/Exit) — top 8 by CAGR among vectors that respect the cap:**

| name | CAGR_ev | MaxDD_ev | CAGR_A_ev | CAGR_B_ev | MaxDD_A_ev | MaxDD_B_ev | 12M beat S&P | P(-30%) | w_growth_level | w_growth_durability | w_profitability | w_returns_on_capital | w_earnings_quality | w_balance_sheet |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| refined from random 294 #9 | +27.8% | -23.9% | +22.6% | +33.2% | -23.6% | -23.9% | 59% | 10% | 26% | 44% | 18% | 0% | 3% | 10% |
| refined from Only growth_durability #26 | +26.2% | -27.8% | +21.0% | +31.6% | -27.8% | -22.4% | 59% | 10% | 4% | 85% | 4% | 2% | 0% | 5% |
| refined from Only growth_durability #14 | +26.1% | -27.8% | +20.4% | +32.1% | -27.8% | -22.9% | 59% | 11% | 3% | 97% | 0% | 0% | 0% | 0% |
| refined from Only growth_durability #3 | +26.1% | -27.8% | +20.9% | +31.5% | -27.8% | -22.4% | 59% | 10% | 2% | 89% | 4% | 1% | 0% | 5% |
| refined from Only growth_durability #2 | +25.8% | -27.8% | +20.4% | +31.4% | -27.8% | -22.9% | 59% | 10% | 2% | 98% | 0% | 0% | 0% | 0% |
| random 148 | +23.0% | -28.3% | +21.3% | +24.6% | -28.3% | -18.1% | 60% | 5% | 20% | 2% | 3% | 36% | 11% | 28% |
| refined from random 111 #2 | +22.6% | -23.9% | +19.1% | +26.2% | -23.9% | -20.1% | 60% | 7% | 30% | 21% | 4% | 11% | 8% | 27% |
| random 182 | +22.1% | -28.1% | +18.8% | +25.5% | -28.1% | -19.9% | 58% | 7% | 2% | 26% | 26% | 32% | 12% | 3% |

**Event-driven email rule + market TCB switch — top 8 by CAGR among vectors that respect the cap:**

| name | CAGR_evb | MaxDD_evb | CAGR_A_evb | CAGR_B_evb | MaxDD_A_evb | MaxDD_B_evb | 12M beat S&P | P(-30%) | w_growth_level | w_growth_durability | w_profitability | w_returns_on_capital | w_earnings_quality | w_balance_sheet |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| refined from Growth only (level+durability) #11 | +25.0% | -29.6% | +17.1% | +33.4% | -29.6% | -24.5% | 59% | 10% | 45% | 42% | 5% | 0% | 8% | 0% |
| refined from random 294 #12 | +24.4% | -27.3% | +20.7% | +28.1% | -27.3% | -21.5% | 59% | 10% | 30% | 46% | 17% | 0% | 7% | 0% |
| refined from random 294 #9 | +23.9% | -23.9% | +20.7% | +27.2% | -17.2% | -23.9% | 59% | 10% | 26% | 44% | 18% | 0% | 3% | 10% |
| refined from random 294 #17 | +23.8% | -27.3% | +15.9% | +32.2% | -27.3% | -25.7% | 59% | 10% | 29% | 48% | 7% | 1% | 15% | 0% |
| refined from Growth only (level+durability) #20 | +23.6% | -29.6% | +17.1% | +30.4% | -29.6% | -25.3% | 59% | 10% | 49% | 39% | 0% | 4% | 8% | 0% |
| refined from random 294 #19 | +23.6% | -22.2% | +19.8% | +27.4% | -22.2% | -22.2% | 59% | 10% | 28% | 44% | 17% | 0% | 3% | 8% |
| refined from random 294 #3 | +23.4% | -27.7% | +18.0% | +29.1% | -27.7% | -22.7% | 59% | 10% | 35% | 47% | 6% | 0% | 5% | 6% |
| refined from Growth only (level+durability) #12 | +23.3% | -29.6% | +17.3% | +29.6% | -29.6% | -24.5% | 59% | 11% | 45% | 45% | 3% | 1% | 6% | 0% |

**Structured vectors and the proposed candidates, all four structures** (CAGR / max DD):

| name | weights | Monthly | Monthly + TCB | Event-driven | Event-driven + TCB | Meets cap (ev + TCB) | Win rate (ev) | Trades (ev) |
|---|---|---|---|---|---|---|---:|---:|
| Growth only (level+durability) | 50/50/0/0/0/0 | +27.3% / -42.5% | +23.3% / -28.1% | +26.3% / -41.0% | +22.9% / -30.0% | yes | 50% | 513 |
| Only growth_durability | 0/100/0/0/0/0 | +22.8% / -57.4% | +21.3% / -29.9% | +24.0% / -44.5% | +21.8% / -22.9% | yes | 50% | 516 |
| Proposed 30/30/10/0/20/10 | 30/30/10/0/20/10 | +27.5% / -44.4% | +23.8% / -34.8% | +25.8% / -33.4% | +21.8% / -28.2% | yes | 50% | 532 |
| Growth + earnings quality | 33/33/0/0/33/0 | +22.5% / -58.0% | +21.0% / -49.5% | +22.6% / -59.4% | +21.6% / -27.8% | yes | 49% | 547 |
| Durability-heavy 20/40/10/0/20/10 | 20/40/10/0/20/10 | +25.5% / -44.4% | +21.8% / -34.0% | +24.9% / -33.4% | +20.8% / -28.2% | yes | 50% | 532 |
| Current without earnings quality | 29/21/21/14/0/14 | +20.5% / -36.0% | +17.1% / -35.6% | +22.1% / -30.3% | +18.8% / -30.3% | no | 49% | 516 |
| Only earnings_quality | 0/0/0/0/100/0 | +17.4% / -49.2% | +17.9% / -30.2% | +18.9% / -40.2% | +18.1% / -27.6% | yes | 52% | 572 |
| Current (20/15/15/10/15/10) | 24/18/18/12/18/12 | +20.3% / -50.3% | +18.0% / -31.4% | +20.3% / -39.5% | +17.5% / -24.1% | yes | 49% | 545 |
| Only balance_sheet | 0/0/0/0/0/100 | +17.0% / -40.7% | +16.6% / -38.2% | +19.3% / -34.6% | +17.5% / -33.8% | no | 54% | 502 |
| Equal weights | 17/17/17/17/17/17 | +16.6% / -50.3% | +16.6% / -30.8% | +20.5% / -26.8% | +17.5% / -22.2% | yes | 50% | 542 |
| Only growth_level | 100/0/0/0/0/0 | +24.3% / -44.2% | +19.4% / -34.7% | +20.7% / -45.5% | +17.2% / -39.6% | no | 51% | 502 |
| Current, quality doubled | 17/12/25/17/12/17 | +17.7% / -50.2% | +17.7% / -30.3% | +19.2% / -32.7% | +17.1% / -21.5% | yes | 50% | 543 |
| Proposed, ROIC kept 30/25/10/5/20/10 | 30/25/10/5/20/10 | +21.4% / -46.1% | +17.8% / -37.5% | +20.7% / -29.3% | +16.4% / -31.3% | no | 49% | 542 |
| Proposed-lite 25/25/15/5/20/10 | 25/25/15/5/20/10 | +20.4% / -46.4% | +16.6% / -32.1% | +19.4% / -33.4% | +15.3% / -31.5% | no | 48% | 537 |
| Current, growth doubled | 33/25/12/8/12/8 | +23.2% / -36.9% | +17.7% / -36.9% | +18.8% / -38.1% | +15.3% / -32.9% | no | 48% | 525 |
| Quality only (profit+ROIC+balance) | 0/0/33/33/0/33 | +15.7% / -37.7% | +13.8% / -27.3% | +14.9% / -51.4% | +14.5% / -33.6% | no | 53% | 478 |
| Only returns_on_capital | 0/0/0/100/0/0 | +16.5% / -32.3% | +15.0% / -22.4% | +13.7% / -48.8% | +13.2% / -38.0% | no | 54% | 451 |
| Only profitability | 0/0/100/0/0/0 | +16.9% / -31.3% | +13.7% / -31.3% | +15.7% / -33.7% | +12.8% / -33.7% | no | 50% | 521 |

**Calendar years — recommended structure (event-driven + market TCB): winner vs current weights, and today's monthly rule, vs S&P:**

| Year | Winner (ev + TCB) | Current weights (ev + TCB) | Current weights, monthly, no switch | S&P 500 | Months |
|---|---:|---:|---:|---:|---:|
| 2008 | -25.9% | -9.6% | -49.5% | -38.5% | 12 |
| 2009 | +11.7% | +14.4% | +43.7% | +23.5% | 12 |
| 2010 | +41.3% | +36.8% | +57.4% | +12.8% | 12 |
| 2011 | +9.3% | +7.3% | +5.1% | -0.0% | 12 |
| 2012 | +12.5% | +5.6% | -2.0% | +13.4% | 12 |
| 2013 | +54.9% | +50.0% | +54.5% | +29.6% | 12 |
| 2014 | +29.4% | +24.2% | +28.6% | +11.4% | 12 |
| 2015 | +14.8% | -2.0% | +4.0% | -0.7% | 12 |
| 2016 | +2.6% | +3.3% | +4.8% | +9.5% | 12 |
| 2017 | +58.2% | +50.4% | +50.3% | +19.4% | 12 |
| 2018 | +33.7% | +14.8% | +12.1% | -6.2% | 12 |
| 2019 | +37.1% | +19.5% | +41.2% | +28.9% | 12 |
| 2020 | +43.7% | +19.4% | +54.6% | +16.3% | 12 |
| 2021 | +21.9% | +35.4% | +35.5% | +26.9% | 12 |
| 2022 | -0.7% | -19.1% | -23.2% | -19.4% | 12 |
| 2023 | +67.3% | +39.4% | +39.7% | +24.2% | 12 |
| 2024 | +43.7% | +38.1% | +45.5% | +23.3% | 12 |
| 2025 | +16.1% | +16.0% | +36.3% | +16.4% | 12 |
| 2026 | +44.6% | +18.1% | +23.6% | +5.6% | 12 |

Years ahead of the S&P (full years): Winner (ev + TCB) 14 of 19, Current weights (ev + TCB) 13 of 19, Current weights, monthly, no switch 15 of 19.


**Which sub-scores move the outcome** (Spearman correlation of a sub-score's weight with the outcome across the random vectors, monthly structure; positive = more weight helps):

| Sub-score | vs CAGR | vs MaxDD (shallower) | vs beat rate | vs P(−30%) (fewer) |
|---|---:|---:|---:|---:|
| growth_level | 0.36 | 0.13 | 0.12 | -0.39 |
| growth_durability | 0.45 | 0.11 | -0.20 | -0.58 |
| profitability | -0.05 | -0.24 | -0.53 | -0.11 |
| returns_on_capital | -0.36 | 0.33 | -0.12 | 0.52 |
| earnings_quality | 0.07 | -0.43 | 0.26 | 0.03 |
| balance_sheet | -0.45 | 0.14 | 0.60 | 0.47 |

## C. Exclusions — what the banks, insurers, REITs, energy, utilities and commodity names would have done

Every name with fundamentals was scored a second time with the sector/industry exclusions switched off (size and history gates kept). 'In top decile (no exclusions)' = the excluded names that would have ranked in the top decile.

| Group | Names per month (excluded) | Share of months-rows in top decile | n | 12M excess mean | 12M excess median | 12M beat S&P | P(+50%) | P(-30%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Utilities | 27.65 | 1% | 62 | -2.3% | -14.2% | 31% | 8% | 2% |
| Energy | 19.59 | 10% | 414 | +5.5% | -0.7% | 49% | 19% | 11% |
| REITs / real estate | 18.91 | 5% | 237 | -0.3% | -1.6% | 47% | 3% | 6% |
| Metals & mining | 8.04 | 11% | 168 | +1.5% | -6.8% | 44% | 17% | 12% |
| Other excluded industry | 3.00 | 2% | 12 | -32.4% | -33.8% | 0% | 0% | 17% |
| Airlines | 1.99 | 0% | 0 |  |  |  |  |  |
| Tobacco | 1.95 | 2% | 10 | +7.1% | +8.0% | 70% | 0% | 0% |
| Chemicals | 1.29 | 8% | 22 | +21.0% | +28.0% | 86% | 36% | 0% |
| Agricultural inputs | 1.00 | 30% | 60 | -5.2% | -12.6% | 33% | 10% | 17% |
| Included names in the top decile (current rule) |  |  | 6678 | +15.2% | +7.9% | 60% | 23% | 8% |
| All excluded names that would rank top decile | 83.41 | 6% | 985 | +2.2% | -2.9% | 46% | 13% | 9% |

**Portfolios:**

| Portfolio | CAGR | MaxDD | Sharpe | Hit months | Avg names | Share excluded-group names |
|---|---:|---:|---:|---:|---:|---:|
| Top decile ∩ buy state — exclusions ON (current) | +21.0% | -50.0% | 0.98 | 63% | 13.19 | 0% |
| Top decile ∩ buy state — exclusions OFF | +19.9% | -51.5% | 0.97 | 63% | 17.86 | 9% |
| Top decile, any state — exclusions ON | +22.3% | -48.6% | 1.05 | 65% | 31.12 | 0% |
| Top decile, any state — exclusions OFF | +20.5% | -48.5% | 1.04 | 64% | 44.11 | 10% |

## D. Circuit breaker — Raul's Tape Circuit Breaker (TCB-lite) as exit and as regime filter

TCB-lite per stock: shock (≤ −8% / −3σ day in 15 sessions), drawdown ≤ −20% from the 250-day high, distribution (≥4 heavy-volume down days in 20), trend break (close < SMA50, SMA50 falling, SMA20 < SMA50); L2 = three components or shock+drawdown or ≤ −30%; L3 = L2 with trend break or stop-out; ratchets up, resets after 10 closes above SMA50 inside −15%. BREAKING and Distribution v2 are not replicated.

**Monthly re-selection with the breaker as an extra filter:**

| Portfolio | CAGR | MaxDD | Sharpe | Calmar | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Top decile ∩ buy state (current) | +21.0% | -50.0% | 0.98 | 0.42 | 63% | 13.19 |
| … and TCB < L2 | +21.1% | -50.3% | 0.99 | 0.42 | 62% | 12.85 |
| … and TCB < L3 | +21.4% | -50.3% | 0.99 | 0.43 | 62% | 12.96 |
| Top decile, not Caution/Exit (hold through Base) | +22.9% | -45.8% | 1.07 | 0.50 | 67% | 18.41 |
| Top decile, TCB < L2 instead of the states | +20.5% | -47.7% | 1.01 | 0.43 | 64% | 20.97 |
| Top decile, TCB < L3 instead of the states | +20.5% | -48.5% | 1.00 | 0.42 | 64% | 21.32 |
| Top decile, not Caution/Exit and TCB < L2 | +22.0% | -45.8% | 1.06 | 0.48 | 64% | 17.19 |

(The position-level comparison — exit on Caution/Exit vs TCB L2 vs TCB L3 vs both — is in table A2 above.)


**Market-level breaker (whole portfolio to cash while the index breaker is on):**

| Portfolio | Regime rule | CAGR | MaxDD | Sharpe | Hit months | Months in cash |
|---|---|---:|---:|---:|---:|---:|
| Top decile ∩ buy state | none | +21.0% | -50.0% | 0.98 | 63% | 0 |
| Top decile ∩ buy state | S&P TCB ≥ L2 → cash | +18.7% | -30.8% | 0.96 | 58% | 21 |
| Top decile ∩ buy state | S&P TCB ≥ L3 → cash | +18.7% | -30.8% | 0.96 | 58% | 21 |
| Top decile ∩ buy state | S&P below 200-DMA → cash | +17.8% | -26.6% | 1.06 | 51% | 54 |
| S&P 500 | none | +8.7% | -47.5% | 0.62 | 63% | 0 |
| S&P 500 | S&P TCB ≥ L2 → cash | +8.3% | -24.8% | 0.67 | 57% | 21 |
| S&P 500 | S&P TCB ≥ L3 → cash | +8.3% | -24.8% | 0.67 | 57% | 21 |
| S&P 500 | S&P below 200-DMA → cash | +8.0% | -23.3% | 0.80 | 50% | 54 |
| Event-driven: new buy state → Caution/Exit | none | +20.7% | -35.6% | 1.01 | 62% | 0 |
| Event-driven: new buy state → Caution/Exit | S&P TCB ≥ L2 → cash | +17.9% | -23.8% | 0.96 | 57% | 21 |
| Event-driven: new buy state → Caution/Exit | S&P TCB ≥ L3 → cash | +17.9% | -23.8% | 0.96 | 57% | 21 |
| Event-driven: new buy state → Caution/Exit | S&P below 200-DMA → cash | +15.0% | -26.4% | 1.00 | 50% | 54 |

**Where the two systems agree** (share of month-rows in each of our states by TCB level):

| State | L0 | L1 | L2 | L3 |
|---|---:|---:|---:|---:|
| Exit | 4% | 21% | 1% | 74% |
| Caution | 39% | 39% | 1% | 21% |
| Ignition | 75% | 19% | 0% | 6% |
| Pullback-buy | 39% | 48% | 3% | 10% |
| Breakout | 90% | 5% | 0% | 4% |
| Confirmed trend | 80% | 18% | 1% | 2% |
| Base | 63% | 28% | 1% | 9% |

## F. Financials lane — banks, insurers, brokers scored on growth, beats, returns on capital and dilution

Names scored in the lane: 42 per month-end on average; 2.1 in the top decile and a buy state.

**Per pick, 12 months, no exit rule:**

| Selection | n | 12M excess mean | 12M excess median | 12M beat S&P | P(+50%) | P(+100%) | P(-30%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lane, all scored (base rate) | 9108 | +3.7% | +1.9% | 54% | 10% | 2% | 5% |
| Lane top quintile | 1940 | +4.6% | +2.7% | 55% | 9% | 2% | 4% |
| Lane top decile | 1009 | +5.4% | +1.7% | 54% | 11% | 2% | 4% |
| Lane top decile ∩ buy state | 331 | +2.0% | -0.5% | 49% | 9% | 1% | 5% |
| Lane top quintile ∩ buy state | 590 | +1.9% | +1.4% | 53% | 7% | 1% | 4% |
| Core top decile ∩ buy state (reference) | 2801 | +15.1% | +7.7% | 59% | 22% | 6% | 8% |

**Portfolios:**

| Portfolio | CAGR | MaxDD | Sharpe | Hit months | Avg names | Trades | Win rate | Avg trade | Avg months held |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Lane top decile ∩ buy state | +14.3% | -24.4% | 0.63 | 41% | 2.07 |  |  |  |  |
| Lane top quintile ∩ buy state | +12.2% | -37.1% | 0.65 | 51% | 3.17 |  |  |  |  |
| Lane top decile, not Caution/Exit | +12.6% | -44.3% | 0.61 | 55% | 3.05 |  |  |  |  |
| Lane, all scored, equal weight | +12.1% | -57.6% | 0.65 | 63% | 42.25 |  |  |  |  |
| Core top decile ∩ buy state (reference) | +21.0% | -50.0% | 0.98 | 63% | 13.19 |  |  |  |  |
| Core + lane top deciles ∩ buy state (one portfolio) | +20.0% | -50.6% | 0.96 | 63% | 14.72 |  |  |  |  |
| Event-driven: lane top decile, new buy state → Caution or Exit (current) | +19.2% | -32.2% | 0.77 | 49% | 2.91 | 79 | 44% | +12.7% | 6.92 |
| Event-driven: lane top decile, new buy state → Caution/Exit or TCB L2 | +19.6% | -32.2% | 0.78 | 48% | 2.86 | 80 | 44% | +12.8% | 6.72 |
| Event-driven: lane top decile, new buy state → TCB L3 (sell) | +18.5% | -25.5% | 0.84 | 55% | 6.06 | 60 | 62% | +32.5% | 19.40 |

**Most frequent lane names in the top decile and a buy state:**

| Ticker | Months | First | Last | Avg 12M return |
|---|---:|---|---|---:|
| ACGL | 27 | 2010-02 | 2024-09 | +5.8% |
| BAP | 27 | 2007-12 | 2017-02 | +2.7% |
| BNY | 22 | 2013-02 | 2026-04 | +50.9% |
| LPLA | 22 | 2013-05 | 2025-07 | +1.7% |
| FCNCA | 21 | 2018-04 | 2024-07 | +27.6% |
| NU | 19 | 2023-06 | 2026-01 | +11.5% |
| PGR | 19 | 2010-01 | 2020-10 | +20.7% |
| IBKR | 18 | 2008-06 | 2026-07 | +21.3% |
| EG | 17 | 2009-09 | 2021-05 | +13.3% |
| ALL | 16 | 2013-02 | 2026-08 | +2.6% |
| WRB | 13 | 2012-04 | 2022-12 | +2.4% |
| CINF | 12 | 2013-11 | 2022-03 | -5.1% |
| FUTU | 12 | 2020-05 | 2025-10 | +67.8% |
| MKL | 10 | 2010-04 | 2023-09 | +4.8% |
| SCHW | 10 | 2017-01 | 2018-05 | -5.4% |
| AFL | 9 | 2009-09 | 2013-01 | +15.5% |
| AJG | 8 | 2011-02 | 2016-06 | +12.0% |
| TRV | 8 | 2009-10 | 2017-10 | +7.0% |
| GS | 6 | 2013-09 | 2024-10 | +40.6% |
| CFG | 6 | 2017-01 | 2018-03 | -7.3% |

## E. Coverage by year

| Year | Tickers with prices | With fundamentals (any status) | Scored | Avg scored per month-end | Avg top decile ∩ buy per month-end |
|---|---:|---:|---:|---:|---:|
| 2007 | 1296 | 369 | 250 | 250.00 | 14.00 |
| 2008 | 1352 | 383 | 262 | 257.67 | 4.89 |
| 2009 | 1370 | 391 | 267 | 263.92 | 12.38 |
| 2010 | 1408 | 396 | 276 | 272.42 | 13.50 |
| 2011 | 1446 | 409 | 286 | 281.92 | 10.75 |
| 2012 | 1462 | 412 | 288 | 286.17 | 9.58 |
| 2013 | 1481 | 424 | 299 | 293.42 | 14.17 |
| 2014 | 1499 | 431 | 306 | 303.33 | 16.08 |
| 2015 | 1526 | 437 | 311 | 309.58 | 12.33 |
| 2016 | 1561 | 447 | 321 | 317.17 | 9.67 |
| 2017 | 1586 | 454 | 326 | 323.92 | 18.50 |
| 2018 | 1615 | 461 | 333 | 330.00 | 15.33 |
| 2019 | 1646 | 470 | 341 | 336.58 | 11.00 |
| 2020 | 1669 | 482 | 350 | 346.08 | 15.42 |
| 2021 | 1705 | 496 | 361 | 355.00 | 18.08 |
| 2022 | 1743 | 507 | 370 | 366.17 | 5.00 |
| 2023 | 1758 | 510 | 372 | 370.75 | 16.83 |
| 2024 | 1772 | 512 | 374 | 373.17 | 19.75 |
| 2025 | 1786 | 517 | 379 | 377.33 | 14.33 |
| 2026 | 1796 | 521 | 382 | 380.82 | 10.27 |