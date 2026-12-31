# Panel analysis — actions, weights, exclusions, circuit breaker

Panel: 1796 tickers × 228 month-ends (2007-12-31 → 2026-11-30); 75013 scored month-rows. Same caveats as summary.md: today's universe (survivorship), no costs, US fundamentals only, monthly granularity.


## A. Actions — what each entry trigger delivered

Event study: a 'new' state = the name was not in a buy state at the previous month-end. Forward returns are 12-month buy-and-hold from the month-end, excess over the S&P 500; no exit rule applied here (see the event-driven portfolios below for that).


**Score top decile**

| Entry / state | n | 12M excess mean | 12M excess median | 12M beat S&P | P(+50%) | P(+100%) | P(-30%) | 3M excess mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Breakout (new) | 147 | +15.2% | +7.2% | 58% | 25% | 6% | 8% | -0.1% |
| Pullback-buy (new) | 4 | +9.7% | +13.9% | 75% | 0% | 0% | 0% | -3.5% |
| Ignition (new) | 0 |  |  |  |  |  |  |  |
| Confirmed trend (entry from non-buy) | 483 | +13.3% | +7.0% | 57% | 23% | 5% | 6% | +3.4% |
| Any new buy state | 634 | +13.7% | +7.2% | 57% | 23% | 5% | 6% | +2.5% |
| Confirmed trend (persisting) | 1988 | +16.9% | +9.2% | 60% | 23% | 7% | 8% | +4.0% |
| Breakout (any, incl. persisting) | 349 | +12.2% | +4.0% | 54% | 20% | 6% | 8% | +0.7% |
| Any buy state (any month) | 2852 | +15.6% | +8.0% | 59% | 23% | 7% | 8% | +3.5% |
| Base | 1186 | +13.0% | +7.3% | 60% | 21% | 4% | 5% | +2.8% |
| Caution | 1008 | +15.8% | +9.0% | 59% | 25% | 6% | 6% | +3.6% |
| Exit | 1748 | +16.6% | +8.1% | 60% | 26% | 8% | 9% | +4.3% |

**Score top quintile**

| Entry / state | n | 12M excess mean | 12M excess median | 12M beat S&P | P(+50%) | P(+100%) | P(-30%) | 3M excess mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Breakout (new) | 309 | +11.0% | +4.8% | 57% | 19% | 5% | 7% | +0.2% |
| Pullback-buy (new) | 8 | +7.5% | +11.7% | 75% | 0% | 0% | 0% | +0.9% |
| Ignition (new) | 2 | -24.8% | -24.8% | 50% | 0% | 0% | 50% | +3.6% |
| Confirmed trend (entry from non-buy) | 1003 | +11.6% | +5.9% | 58% | 20% | 4% | 6% | +2.3% |
| Any new buy state | 1322 | +11.4% | +5.9% | 58% | 19% | 4% | 6% | +1.8% |
| Confirmed trend (persisting) | 3766 | +13.5% | +6.2% | 59% | 21% | 6% | 6% | +3.0% |
| Breakout (any, incl. persisting) | 682 | +10.4% | +4.3% | 55% | 18% | 5% | 7% | +0.8% |
| Any buy state (any month) | 5511 | +12.7% | +5.9% | 58% | 20% | 5% | 7% | +2.6% |
| Base | 2633 | +10.3% | +5.8% | 59% | 17% | 3% | 5% | +2.2% |
| Caution | 2114 | +11.9% | +6.7% | 58% | 21% | 4% | 7% | +2.3% |
| Exit | 3543 | +14.9% | +7.6% | 61% | 23% | 7% | 8% | +3.7% |

**Any score (all scored)**

| Entry / state | n | 12M excess mean | 12M excess median | 12M beat S&P | P(+50%) | P(+100%) | P(-30%) | 3M excess mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Breakout (new) | 1394 | +7.4% | +2.5% | 55% | 14% | 3% | 4% | +1.1% |
| Pullback-buy (new) | 35 | -0.2% | -6.2% | 49% | 3% | 3% | 6% | -5.1% |
| Ignition (new) | 4 | -12.9% | -13.6% | 50% | 0% | 0% | 50% | +1.2% |
| Confirmed trend (entry from non-buy) | 4808 | +8.9% | +4.0% | 57% | 14% | 3% | 4% | +1.8% |
| Any new buy state | 6241 | +8.5% | +3.6% | 56% | 14% | 3% | 4% | +1.6% |
| Confirmed trend (persisting) | 13711 | +9.1% | +4.5% | 57% | 14% | 3% | 4% | +1.9% |
| Breakout (any, incl. persisting) | 2449 | +8.7% | +3.3% | 56% | 15% | 4% | 4% | +1.3% |
| Any buy state (any month) | 21138 | +9.0% | +4.2% | 57% | 14% | 3% | 4% | +1.8% |
| Base | 17124 | +6.1% | +3.2% | 56% | 10% | 2% | 4% | +1.5% |
| Caution | 11451 | +7.4% | +3.2% | 55% | 14% | 3% | 5% | +1.7% |
| Exit | 21003 | +12.3% | +6.0% | 59% | 20% | 6% | 7% | +3.2% |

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
| Score top decile | Any new buy state | Caution or Exit (current) | +21.7% | -36.6% | 1.04 | 0.59 | 62% | 61% | 16.48 | 525 | 49% | 45% | +17.8% | -0.5% | 14% | 2% | 6.91 |
| Score top decile | Any new buy state | Exit only | +18.0% | -38.8% | 0.93 | 0.46 | 62% | 60% | 21.51 | 428 | 53% | 44% | +26.5% | +3.1% | 19% | 3% | 10.95 |
| Score top decile | Any new buy state | TCB L2 (de-risk) | +20.1% | -40.0% | 1.01 | 0.50 | 61% | 60% | 21.33 | 468 | 55% | 49% | +21.9% | +5.9% | 19% | 2% | 9.91 |
| Score top decile | Any new buy state | TCB L3 (sell) | +20.3% | -40.0% | 1.04 | 0.51 | 63% | 64% | 22.13 | 459 | 55% | 49% | +25.7% | +5.9% | 20% | 3% | 10.50 |
| Score top decile | Any new buy state | Caution/Exit or TCB L2 | +22.2% | -34.0% | 1.06 | 0.65 | 61% | 61% | 15.29 | 551 | 48% | 46% | +14.9% | -0.7% | 13% | 1% | 6.08 |
| Score top decile | Any new buy state | Caution/Exit or score leaves top quintile | +21.6% | -36.6% | 1.01 | 0.59 | 63% | 60% | 14.13 | 530 | 50% | 45% | +14.9% | -0.3% | 11% | 2% | 5.86 |
| Score top decile | Any new buy state | Score leaves top quintile only (no tape exit) | +21.0% | -53.5% | 0.98 | 0.39 | 63% | 64% | 26.62 | 305 | 67% | 54% | +80.5% | +14.0% | 27% | 6% | 18.41 |
| Score top decile | Breakout (new) | Caution or Exit (current) | +20.2% | -27.1% | 0.99 | 0.75 | 58% | 58% | 5.13 | 149 | 50% | 47% | +18.6% | -0.5% | 13% | 1% | 7.31 |
| Score top decile | Breakout (new) | Exit only | +14.5% | -45.6% | 0.75 | 0.32 | 56% | 59% | 7.40 | 142 | 54% | 44% | +25.5% | +3.3% | 21% | 3% | 11.07 |
| Score top decile | Breakout (new) | TCB L2 (de-risk) | +16.6% | -28.8% | 0.90 | 0.58 | 55% | 56% | 7.18 | 144 | 49% | 46% | +23.1% | -0.9% | 19% | 2% | 10.44 |
| Score top decile | Breakout (new) | Caution/Exit or TCB L2 | +16.8% | -40.0% | 0.82 | 0.42 | 54% | 54% | 4.58 | 150 | 45% | 44% | +15.5% | -1.5% | 12% | 1% | 6.27 |
| Score top decile | Pullback-buy (new) | Caution or Exit (current) | +0.4% | -36.4% | 0.09 | 0.01 | 3% | 37% | 1.07 | 4 | 25% | 25% | +1.5% | -12.2% | 0% | 0% | 4.00 |
| Score top decile | Pullback-buy (new) | Exit only | -1.1% | -36.4% | -0.04 | -0.03 | 4% | 37% | 1.06 | 4 | 25% | 0% | -7.7% | -12.2% | 0% | 0% | 4.75 |
| Score top decile | Pullback-buy (new) | TCB L2 (de-risk) | -1.6% | -42.8% | -0.20 | -0.04 | 2% | 35% | 1.09 | 4 | 25% | 25% | -9.7% | -14.5% | 0% | 0% | 3.00 |
| Score top decile | Pullback-buy (new) | Caution/Exit or TCB L2 | -1.0% | -36.4% | -0.13 | -0.03 | 2% | 36% | 1.10 | 4 | 25% | 25% | -7.6% | -12.2% | 0% | 0% | 2.75 |
| Score top decile | Breakout or Pullback-buy (new) | Caution or Exit (current) | +20.7% | -27.1% | 1.00 | 0.76 | 58% | 59% | 5.21 | 153 | 49% | 46% | +18.1% | -0.7% | 13% | 1% | 7.22 |
| Score top decile | Breakout or Pullback-buy (new) | Exit only | +14.5% | -45.9% | 0.75 | 0.32 | 57% | 59% | 7.49 | 146 | 53% | 42% | +24.6% | +3.0% | 21% | 3% | 10.89 |
| Score top decile | Breakout or Pullback-buy (new) | TCB L2 (de-risk) | +16.6% | -28.8% | 0.90 | 0.58 | 55% | 56% | 7.24 | 148 | 49% | 45% | +22.2% | -1.2% | 18% | 2% | 10.24 |
| Score top decile | Breakout or Pullback-buy (new) | TCB L3 (sell) | +16.9% | -28.8% | 0.91 | 0.59 | 55% | 57% | 7.70 | 147 | 50% | 46% | +24.2% | -0.7% | 20% | 3% | 10.98 |
| Score top decile | Breakout or Pullback-buy (new) | Caution/Exit or TCB L2 | +16.9% | -40.0% | 0.83 | 0.42 | 54% | 55% | 4.64 | 154 | 44% | 44% | +14.9% | -1.7% | 12% | 1% | 6.18 |
| Score top decile | Breakout or Pullback-buy (new) | Caution/Exit or score leaves top quintile | +22.2% | -27.1% | 1.01 | 0.82 | 57% | 61% | 4.40 | 153 | 49% | 44% | +16.4% | -0.7% | 10% | 1% | 6.07 |
| Score top decile | Breakout or Pullback-buy (new) | Score leaves top quintile only (no tape exit) | +21.0% | -37.9% | 1.05 | 0.56 | 63% | 58% | 11.65 | 120 | 64% | 49% | +92.5% | +11.2% | 28% | 8% | 18.84 |
| Score top decile | Confirmed trend (entry from non-buy) | Caution or Exit (current) | +24.7% | -34.0% | 1.14 | 0.73 | 62% | 61% | 12.99 | 415 | 50% | 45% | +18.4% | +0.2% | 14% | 2% | 6.83 |
| Score top decile | Confirmed trend (entry from non-buy) | Exit only | +20.0% | -36.3% | 1.00 | 0.55 | 61% | 61% | 17.76 | 350 | 52% | 44% | +26.5% | +2.1% | 19% | 3% | 10.98 |
| Score top decile | Confirmed trend (entry from non-buy) | TCB L2 (de-risk) | +20.7% | -40.0% | 1.02 | 0.52 | 64% | 61% | 17.94 | 380 | 56% | 51% | +22.6% | +6.5% | 21% | 2% | 10.23 |
| Score top decile | Confirmed trend (entry from non-buy) | Caution/Exit or TCB L2 | +24.2% | -34.0% | 1.13 | 0.71 | 61% | 59% | 12.04 | 431 | 50% | 46% | +15.3% | +0.2% | 13% | 1% | 6.05 |
| Score top decile | Any buy state (enter whenever in one) | Caution or Exit (current) | +21.4% | -43.8% | 1.05 | 0.49 | 63% | 61% | 21.34 | 681 | 51% | 45% | +18.4% | +0.2% | 14% | 2% | 7.00 |
| Score top decile | Any buy state (enter whenever in one) | Exit only | +17.8% | -46.4% | 0.92 | 0.38 | 63% | 62% | 28.09 | 554 | 54% | 44% | +27.1% | +3.8% | 19% | 3% | 11.25 |
| Score top decile | Any buy state (enter whenever in one) | TCB L2 (de-risk) | +19.1% | -43.6% | 1.00 | 0.44 | 64% | 62% | 28.35 | 667 | 54% | 49% | +21.2% | +4.2% | 18% | 2% | 9.39 |
| Score top decile | Any buy state (enter whenever in one) | Caution/Exit or TCB L2 | +21.1% | -40.3% | 1.06 | 0.52 | 62% | 62% | 20.61 | 779 | 49% | 45% | +14.8% | -0.5% | 12% | 1% | 5.87 |
| Score top quintile | Any new buy state | Caution or Exit (current) | +18.1% | -39.8% | 0.96 | 0.45 | 64% | 62% | 31.62 | 1046 | 49% | 42% | +15.2% | -0.5% | 11% | 1% | 6.72 |
| Score top quintile | Any new buy state | Caution/Exit or TCB L2 | +16.8% | -35.3% | 0.93 | 0.47 | 62% | 60% | 29.19 | 1096 | 49% | 43% | +11.9% | -0.5% | 10% | 1% | 5.91 |
| Score top quintile | Breakout or Pullback-buy (new) | Caution or Exit (current) | +19.4% | -26.5% | 1.00 | 0.73 | 57% | 62% | 10.59 | 314 | 54% | 46% | +16.1% | +2.0% | 11% | 1% | 7.41 |
| Score top quintile | Breakout or Pullback-buy (new) | Caution/Exit or TCB L2 | +18.4% | -27.7% | 0.94 | 0.66 | 56% | 60% | 9.40 | 315 | 53% | 44% | +13.5% | +1.1% | 10% | 0% | 6.48 |
| Inflection list | Any new buy state | Caution or Exit (current) | +18.7% | -44.4% | 1.02 | 0.42 | 64% | 66% | 58.88 | 1948 | 52% | 43% | +14.1% | +0.9% | 10% | 1% | 6.84 |
| Inflection list | Any new buy state | Caution/Exit or TCB L2 | +18.2% | -33.0% | 1.05 | 0.55 | 63% | 65% | 55.34 | 2011 | 52% | 43% | +12.1% | +0.7% | 9% | 1% | 6.15 |
| Inflection list | Breakout or Pullback-buy (new) | Caution or Exit (current) | +20.3% | -35.3% | 1.05 | 0.58 | 63% | 62% | 18.30 | 543 | 55% | 45% | +15.5% | +2.9% | 11% | 1% | 7.43 |
| Inflection list | Breakout or Pullback-buy (new) | Caution/Exit or TCB L2 | +18.2% | -35.2% | 0.97 | 0.52 | 60% | 62% | 16.69 | 546 | 54% | 44% | +12.7% | +1.9% | 10% | 1% | 6.66 |
| Score top decile | Monthly filter: top decile ∩ buy state (reference) | monthly re-selection | +21.4% | -50.6% | 0.99 | 0.42 | 62% | 59% | 13.44 |  |  |  |  |  |  |  |  |
| Score top decile | Monthly filter: top decile, any state (reference) | monthly re-selection | +22.7% | -47.2% | 1.07 | 0.48 | 65% | 63% | 31.68 |  |  |  |  |  |  |  |  |
|  | S&P 500 |  | +8.7% | -47.5% | 0.62 | 0.18 | 63% | 0% |  |  |  |  |  |  |  |  |  |

## B. Weights — is 20/15/15/10/15/10 the right vector?

Portfolio evaluated: score top decile ∩ buy state (the email rule), monthly, equal weight, 228 months. 300 random Dirichlet weight vectors plus 18 structured ones; estimate revisions are not in the backtest, so the six available sub-scores are re-normalised. North Star = average percentile rank of CAGR, max drawdown and the per-pick 12-month beat rate. Walk-forward: half A = before 2017-06-30, half B = after.

**Current weights:** CAGR +20.8%, max DD -51.0%, Sharpe 0.97, per-pick beat 59%, P(+50%) 23%, P(−30%) 7%. Among the random vectors the current one sits at the 65th percentile on CAGR, 19th on drawdown (higher = shallower), 67th on beat rate; North Star rank 160 of 318.

Range across all vectors: CAGR +14.0% … +27.6%; max DD -63.2% … -23.3%; beat rate 55% … 61%.


**Structured vectors** (weights shown as shares of 100):

| name | CAGR | MaxDD | Sharpe | 12M beat S&P | P(+50%) | P(-30%) | CAGR_A | CAGR_B | MaxDD_A | MaxDD_B | North Star | w_growth_level | w_growth_durability | w_profitability | w_returns_on_capital | w_earnings_quality | w_balance_sheet |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Proposed 30/30/10/0/20/10 | +27.6% | -45.1% | 1.04 | 60% | 26% | 9% | +15.7% | +40.7% | -45.1% | -34.2% | 0.75 | 30% | 30% | 10% | 0% | 20% | 10% |
| Current, growth doubled | +24.1% | -36.9% | 1.07 | 59% | 25% | 9% | +17.7% | +30.8% | -32.8% | -36.9% | 0.74 | 33% | 25% | 12% | 8% | 12% | 8% |
| Growth only (level+durability) | +27.3% | -42.5% | 1.05 | 59% | 27% | 11% | +16.3% | +39.2% | -42.5% | -27.0% | 0.67 | 50% | 50% | 0% | 0% | 0% | 0% |
| Durability-heavy 20/40/10/0/20/10 | +25.4% | -45.1% | 1.06 | 59% | 26% | 9% | +17.1% | +34.3% | -45.1% | -35.2% | 0.65 | 20% | 40% | 10% | 0% | 20% | 10% |
| Proposed, ROIC kept 30/25/10/5/20/10 | +22.2% | -45.1% | 0.97 | 59% | 25% | 9% | +16.0% | +28.6% | -45.1% | -38.9% | 0.62 | 30% | 25% | 10% | 5% | 20% | 10% |
| Current without earnings quality | +21.4% | -36.8% | 1.01 | 59% | 22% | 8% | +16.1% | +27.0% | -36.8% | -27.9% | 0.58 | 29% | 21% | 21% | 14% | 0% | 14% |
| Proposed-lite 25/25/15/5/20/10 | +21.8% | -47.1% | 0.97 | 59% | 24% | 8% | +14.3% | +29.7% | -47.1% | -33.0% | 0.54 | 25% | 25% | 15% | 5% | 20% | 10% |
| Only growth_level | +24.8% | -43.5% | 0.93 | 58% | 25% | 10% | +14.0% | +36.6% | -43.5% | -37.1% | 0.52 | 100% | 0% | 0% | 0% | 0% | 0% |
| Only balance_sheet | +15.4% | -42.6% | 0.90 | 61% | 19% | 5% | +14.5% | +16.2% | -42.6% | -22.5% | 0.50 | 0% | 0% | 0% | 0% | 0% | 100% |
| Current (20/15/15/10/15/10) | +20.8% | -51.0% | 0.97 | 59% | 23% | 7% | +12.1% | +30.2% | -51.0% | -27.4% | 0.50 | 24% | 18% | 18% | 12% | 18% | 12% |
| Growth + earnings quality | +23.3% | -58.7% | 0.87 | 59% | 26% | 10% | +12.7% | +34.8% | -58.7% | -50.1% | 0.43 | 33% | 33% | 0% | 0% | 33% | 0% |
| Only growth_durability | +23.0% | -57.4% | 0.92 | 59% | 26% | 11% | +12.1% | +34.9% | -57.4% | -27.5% | 0.41 | 0% | 100% | 0% | 0% | 0% | 0% |
| Current, quality doubled | +17.7% | -50.8% | 0.89 | 59% | 21% | 6% | +11.4% | +24.4% | -50.8% | -24.9% | 0.40 | 17% | 12% | 25% | 17% | 12% | 17% |
| Only returns_on_capital | +16.5% | -32.5% | 0.95 | 58% | 13% | 4% | +13.2% | +19.9% | -32.5% | -25.0% | 0.38 | 0% | 0% | 0% | 100% | 0% | 0% |
| Only profitability | +17.1% | -32.6% | 0.94 | 55% | 16% | 6% | +12.0% | +22.5% | -32.6% | -24.0% | 0.38 | 0% | 0% | 100% | 0% | 0% | 0% |
| Only earnings_quality | +17.3% | -50.8% | 0.85 | 59% | 20% | 6% | +9.5% | +25.6% | -50.8% | -30.5% | 0.35 | 0% | 0% | 0% | 0% | 100% | 0% |
| Quality only (profit+ROIC+balance) | +16.5% | -35.1% | 0.95 | 58% | 14% | 4% | +13.9% | +19.2% | -35.1% | -22.0% | 0.34 | 0% | 0% | 33% | 33% | 0% | 33% |
| Equal weights | +16.7% | -51.9% | 0.83 | 60% | 21% | 6% | +10.1% | +23.6% | -51.9% | -24.2% | 0.34 | 17% | 17% | 17% | 17% | 17% | 17% |

**Top 10 by North Star (all vectors):**

| name | CAGR | MaxDD | Sharpe | 12M beat S&P | P(+50%) | P(-30%) | CAGR_A | CAGR_B | MaxDD_A | MaxDD_B | North Star | w_growth_level | w_growth_durability | w_profitability | w_returns_on_capital | w_earnings_quality | w_balance_sheet |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random 62 | +27.5% | -32.6% | 1.11 | 59% | 26% | 10% | +20.3% | +35.1% | -32.6% | -27.7% | 0.85 | 18% | 52% | 14% | 1% | 7% | 8% |
| random 279 | +23.0% | -35.6% | 1.02 | 60% | 23% | 8% | +17.2% | +29.2% | -35.6% | -31.6% | 0.85 | 39% | 12% | 13% | 3% | 12% | 22% |
| random 125 | +21.5% | -31.9% | 1.04 | 60% | 24% | 8% | +16.1% | +27.3% | -31.9% | -26.9% | 0.85 | 35% | 17% | 6% | 9% | 13% | 19% |
| random 137 | +22.4% | -36.3% | 1.01 | 60% | 23% | 8% | +16.0% | +29.1% | -36.3% | -30.0% | 0.83 | 43% | 5% | 13% | 1% | 10% | 28% |
| random 221 | +21.9% | -31.5% | 1.05 | 60% | 23% | 8% | +16.7% | +27.3% | -31.3% | -31.5% | 0.82 | 27% | 25% | 1% | 12% | 17% | 17% |
| random 264 | +23.3% | -33.5% | 1.07 | 59% | 24% | 7% | +15.8% | +31.3% | -33.5% | -31.0% | 0.82 | 38% | 13% | 7% | 14% | 14% | 13% |
| random 111 | +20.5% | -31.5% | 1.01 | 60% | 24% | 7% | +16.9% | +24.1% | -29.8% | -31.5% | 0.80 | 36% | 21% | 0% | 11% | 8% | 23% |
| random 72 | +22.5% | -32.6% | 1.03 | 59% | 24% | 9% | +19.6% | +25.5% | -31.3% | -32.6% | 0.79 | 27% | 40% | 2% | 11% | 5% | 16% |
| random 284 | +23.4% | -37.7% | 1.04 | 60% | 21% | 6% | +15.9% | +31.4% | -37.7% | -32.3% | 0.78 | 15% | 5% | 16% | 3% | 51% | 10% |
| random 200 | +18.0% | -26.2% | 0.98 | 61% | 18% | 5% | +15.9% | +20.0% | -26.2% | -22.0% | 0.77 | 14% | 2% | 3% | 18% | 1% | 62% |

**Walk-forward check** (optimise on one half, read the other):

| Vector | CAGR half A | CAGR half B | MaxDD half A | MaxDD half B |
|---|---:|---:|---:|---:|
| Best CAGR on half A: random 62 | +20.3% | +35.1% | -32.6% | -27.7% |
| Best CAGR on half B: Proposed 30/30/10/0/20/10 | +15.7% | +40.7% | -45.1% | -34.2% |
| Current weights | +12.1% | +30.2% | -51.0% | -27.4% |
| Equal weights | +10.1% | +23.6% | -51.9% | -24.2% |

**Which sub-scores move the outcome** (Spearman correlation of a sub-score's weight with the outcome, across the random vectors; positive = more weight helps):

| Sub-score | vs CAGR | vs MaxDD (shallower) | vs beat rate | vs P(−30%) (fewer) |
|---|---:|---:|---:|---:|
| growth_level | 0.37 | 0.13 | 0.08 | -0.39 |
| growth_durability | 0.45 | 0.12 | -0.18 | -0.57 |
| profitability | 0.01 | -0.24 | -0.53 | -0.11 |
| returns_on_capital | -0.41 | 0.34 | -0.18 | 0.52 |
| earnings_quality | 0.08 | -0.47 | 0.31 | 0.02 |
| balance_sheet | -0.47 | 0.17 | 0.61 | 0.48 |

## C. Exclusions — what the banks, insurers, REITs, energy, utilities and commodity names would have done

Every name with fundamentals was scored a second time with the sector/industry exclusions switched off (size and history gates kept). 'In top decile (no exclusions)' = the excluded names that would have ranked in the top decile.

| Group | Names per month (excluded) | Share of months-rows in top decile | n | 12M excess mean | 12M excess median | 12M beat S&P | P(+50%) | P(-30%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Utilities | 27.65 | 1% | 58 | -2.9% | -14.7% | 28% | 7% | 2% |
| Insurance | 20.00 | 5% | 216 | -4.3% | -3.3% | 45% | 4% | 2% |
| Energy | 19.59 | 10% | 442 | +5.5% | -0.7% | 49% | 19% | 10% |
| REITs / real estate | 18.91 | 6% | 257 | -0.1% | -2.0% | 46% | 4% | 6% |
| Banks | 15.82 | 3% | 96 | +18.9% | +21.0% | 72% | 32% | 7% |
| Metals & mining | 8.04 | 12% | 173 | +1.7% | -7.0% | 43% | 17% | 13% |
| Other excluded industry | 3.29 | 2% | 15 | -34.3% | -34.6% | 0% | 0% | 33% |
| Airlines | 1.99 | 0% | 0 |  |  |  |  |  |
| Tobacco | 1.95 | 2% | 11 | +7.0% | +7.2% | 73% | 0% | 0% |
| Chemicals | 1.29 | 8% | 22 | +21.0% | +28.0% | 86% | 36% | 0% |
| Agricultural inputs | 1.00 | 30% | 60 | -5.2% | -12.6% | 33% | 10% | 17% |
| Included names in the top decile (current rule) |  |  | 6794 | +15.4% | +7.9% | 59% | 24% | 8% |
| All excluded names that would rank top decile | 119.53 | 5% | 1350 | +2.3% | -1.6% | 47% | 13% | 8% |

**Portfolios:**

| Portfolio | CAGR | MaxDD | Sharpe | Hit months | Avg names | Share excluded-group names |
|---|---:|---:|---:|---:|---:|---:|
| Top decile ∩ buy state — exclusions ON (current) | +21.4% | -50.6% | 0.99 | 62% | 13.44 | 0% |
| Top decile ∩ buy state — exclusions OFF | +21.1% | -50.8% | 1.01 | 63% | 17.96 | 13% |
| Top decile, any state — exclusions ON | +22.7% | -47.2% | 1.07 | 65% | 31.68 | 0% |
| Top decile, any state — exclusions OFF | +21.3% | -46.5% | 1.07 | 64% | 43.55 | 14% |

## D. Circuit breaker — Raul's Tape Circuit Breaker (TCB-lite) as exit and as regime filter

TCB-lite per stock: shock (≤ −8% / −3σ day in 15 sessions), drawdown ≤ −20% from the 250-day high, distribution (≥4 heavy-volume down days in 20), trend break (close < SMA50, SMA50 falling, SMA20 < SMA50); L2 = three components or shock+drawdown or ≤ −30%; L3 = L2 with trend break or stop-out; ratchets up, resets after 10 closes above SMA50 inside −15%. BREAKING and Distribution v2 are not replicated.

**Monthly re-selection with the breaker as an extra filter:**

| Portfolio | CAGR | MaxDD | Sharpe | Calmar | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Top decile ∩ buy state (current) | +21.4% | -50.6% | 0.99 | 0.42 | 62% | 13.44 |
| … and TCB < L2 | +21.6% | -51.0% | 1.00 | 0.42 | 61% | 13.07 |
| … and TCB < L3 | +21.8% | -51.0% | 1.00 | 0.43 | 61% | 13.19 |
| Top decile, not Caution/Exit (hold through Base) | +23.2% | -46.3% | 1.07 | 0.50 | 66% | 18.69 |
| Top decile, TCB < L2 instead of the states | +20.4% | -48.4% | 1.00 | 0.42 | 63% | 21.27 |
| Top decile, TCB < L3 instead of the states | +20.4% | -49.1% | 0.99 | 0.42 | 64% | 21.64 |
| Top decile, not Caution/Exit and TCB < L2 | +22.1% | -46.4% | 1.06 | 0.48 | 64% | 17.42 |

(The position-level comparison — exit on Caution/Exit vs TCB L2 vs TCB L3 vs both — is in table A2 above.)


**Market-level breaker (whole portfolio to cash while the index breaker is on):**

| Portfolio | Regime rule | CAGR | MaxDD | Sharpe | Hit months | Months in cash |
|---|---|---:|---:|---:|---:|---:|
| Top decile ∩ buy state | none | +21.4% | -50.6% | 0.99 | 62% | 0 |
| Top decile ∩ buy state | S&P TCB ≥ L2 → cash | +18.9% | -31.9% | 0.96 | 57% | 21 |
| Top decile ∩ buy state | S&P TCB ≥ L3 → cash | +18.9% | -31.9% | 0.96 | 57% | 21 |
| Top decile ∩ buy state | S&P below 200-DMA → cash | +18.4% | -26.6% | 1.07 | 50% | 54 |
| S&P 500 | none | +8.7% | -47.5% | 0.62 | 63% | 0 |
| S&P 500 | S&P TCB ≥ L2 → cash | +8.3% | -24.8% | 0.67 | 57% | 21 |
| S&P 500 | S&P TCB ≥ L3 → cash | +8.3% | -24.8% | 0.67 | 57% | 21 |
| S&P 500 | S&P below 200-DMA → cash | +8.0% | -23.3% | 0.80 | 50% | 54 |
| Event-driven: new buy state → Caution/Exit | none | +21.7% | -36.6% | 1.04 | 62% | 0 |
| Event-driven: new buy state → Caution/Exit | S&P TCB ≥ L2 → cash | +18.7% | -23.8% | 0.99 | 57% | 21 |
| Event-driven: new buy state → Caution/Exit | S&P TCB ≥ L3 → cash | +18.7% | -23.8% | 0.99 | 57% | 21 |
| Event-driven: new buy state → Caution/Exit | S&P below 200-DMA → cash | +15.9% | -26.4% | 1.03 | 50% | 54 |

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

## E. Coverage by year

| Year | Tickers with prices | With fundamentals (any status) | Scored | Avg scored per month-end | Avg top decile ∩ buy per month-end |
|---|---:|---:|---:|---:|---:|
| 2007 | 1296 | 369 | 253 | 253.00 | 14.00 |
| 2008 | 1352 | 383 | 266 | 261.58 | 5.00 |
| 2009 | 1370 | 391 | 271 | 267.92 | 12.62 |
| 2010 | 1408 | 396 | 280 | 276.42 | 13.58 |
| 2011 | 1446 | 409 | 291 | 286.25 | 11.25 |
| 2012 | 1462 | 412 | 293 | 291.17 | 9.67 |
| 2013 | 1481 | 424 | 304 | 298.42 | 14.50 |
| 2014 | 1499 | 431 | 311 | 308.33 | 16.25 |
| 2015 | 1526 | 437 | 316 | 314.58 | 12.58 |
| 2016 | 1561 | 447 | 326 | 322.17 | 9.75 |
| 2017 | 1586 | 454 | 331 | 328.92 | 18.75 |
| 2018 | 1615 | 461 | 338 | 335.00 | 15.33 |
| 2019 | 1646 | 470 | 347 | 341.67 | 10.42 |
| 2020 | 1669 | 482 | 358 | 353.42 | 15.67 |
| 2021 | 1705 | 496 | 369 | 363.00 | 18.50 |
| 2022 | 1743 | 507 | 379 | 374.83 | 5.08 |
| 2023 | 1758 | 510 | 381 | 379.75 | 17.00 |
| 2024 | 1772 | 512 | 383 | 382.17 | 20.67 |
| 2025 | 1786 | 517 | 388 | 386.33 | 15.33 |
| 2026 | 1796 | 521 | 392 | 390.64 | 10.73 |