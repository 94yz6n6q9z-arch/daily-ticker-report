# Panel analysis — actions, weights, exclusions, circuit breaker

Panel: 1830 tickers × 180 month-ends (2011-12-30 → 2026-11-30); 60738 scored month-rows. Same caveats as summary.md: today's universe (survivorship), no costs, US fundamentals only, monthly granularity.


## A. Actions — what each entry trigger delivered

Event study: a 'new' state = the name was not in a buy state at the previous month-end. Forward returns are 12-month buy-and-hold from the month-end, excess over the S&P 500; no exit rule applied here (see the event-driven portfolios below for that).


**Score top decile**

| Entry / state | n | 12M excess mean | 12M excess median | 12M beat S&P | P(+50%) | P(+100%) | P(-30%) | 3M excess mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Breakout (new) | 129 | +15.1% | +7.0% | 57% | 27% | 6% | 7% | -0.0% |
| Pullback-buy (new) | 2 | -1.3% | -1.3% | 50% | 0% | 0% | 0% | +0.8% |
| Ignition (new) | 0 |  |  |  |  |  |  |  |
| Confirmed trend (entry from non-buy) | 405 | +12.4% | +7.0% | 57% | 22% | 5% | 6% | +2.4% |
| Any new buy state | 536 | +13.0% | +7.0% | 57% | 23% | 5% | 6% | +1.8% |
| Confirmed trend (persisting) | 1647 | +14.3% | +7.3% | 59% | 21% | 6% | 7% | +3.5% |
| Breakout (any, incl. persisting) | 288 | +12.5% | +5.5% | 54% | 22% | 6% | 7% | +1.0% |
| Any buy state (any month) | 2359 | +13.8% | +7.1% | 58% | 21% | 6% | 7% | +3.0% |
| Base | 998 | +12.6% | +7.6% | 61% | 20% | 4% | 5% | +3.0% |
| Caution | 825 | +16.9% | +11.0% | 62% | 27% | 6% | 6% | +4.0% |
| Exit | 1238 | +14.6% | +7.0% | 59% | 26% | 6% | 8% | +3.9% |

**Score top quintile**

| Entry / state | n | 12M excess mean | 12M excess median | 12M beat S&P | P(+50%) | P(+100%) | P(-30%) | 3M excess mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Breakout (new) | 265 | +11.2% | +4.6% | 56% | 22% | 5% | 6% | +0.2% |
| Pullback-buy (new) | 2 | -1.3% | -1.3% | 50% | 0% | 0% | 0% | +0.8% |
| Ignition (new) | 2 | -24.8% | -24.8% | 50% | 0% | 0% | 50% | +3.6% |
| Confirmed trend (entry from non-buy) | 833 | +10.9% | +5.4% | 58% | 19% | 4% | 6% | +1.8% |
| Any new buy state | 1102 | +10.9% | +5.3% | 57% | 20% | 4% | 6% | +1.4% |
| Confirmed trend (persisting) | 3149 | +12.3% | +5.9% | 58% | 20% | 5% | 6% | +2.8% |
| Breakout (any, incl. persisting) | 576 | +10.7% | +4.1% | 54% | 20% | 5% | 6% | +0.7% |
| Any buy state (any month) | 4591 | +11.9% | +5.7% | 58% | 20% | 5% | 6% | +2.4% |
| Base | 2185 | +9.7% | +5.3% | 58% | 17% | 4% | 5% | +2.2% |
| Caution | 1704 | +12.3% | +7.3% | 59% | 21% | 5% | 6% | +2.7% |
| Exit | 2527 | +14.2% | +7.0% | 60% | 24% | 6% | 7% | +3.3% |

**Any score (all scored)**

| Entry / state | n | 12M excess mean | 12M excess median | 12M beat S&P | P(+50%) | P(+100%) | P(-30%) | 3M excess mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Breakout (new) | 1157 | +7.9% | +2.3% | 55% | 15% | 3% | 3% | +1.3% |
| Pullback-buy (new) | 26 | -3.6% | -9.2% | 38% | 4% | 4% | 8% | -5.7% |
| Ignition (new) | 3 | -3.8% | +13.1% | 67% | 0% | 0% | 33% | +9.1% |
| Confirmed trend (entry from non-buy) | 3964 | +8.7% | +3.7% | 56% | 14% | 3% | 4% | +1.6% |
| Any new buy state | 5150 | +8.4% | +3.2% | 56% | 14% | 3% | 4% | +1.5% |
| Confirmed trend (persisting) | 11383 | +8.7% | +4.1% | 57% | 14% | 3% | 4% | +1.9% |
| Breakout (any, incl. persisting) | 2047 | +9.3% | +3.7% | 56% | 16% | 4% | 4% | +1.4% |
| Any buy state (any month) | 17498 | +8.8% | +4.0% | 56% | 14% | 4% | 4% | +1.8% |
| Base | 14525 | +5.8% | +2.9% | 55% | 11% | 2% | 3% | +1.5% |
| Caution | 9320 | +7.2% | +2.8% | 55% | 14% | 3% | 4% | +1.7% |
| Exit | 15206 | +11.6% | +5.4% | 58% | 20% | 5% | 5% | +2.6% |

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
| Score top decile | Any new buy state | Caution or Exit (current) | +22.7% | -23.8% | 1.16 | 0.95 | 64% | 61% | 17.13 | 446 | 49% | 43% | +16.3% | -0.5% | 13% | 2% | 6.92 |
| Score top decile | Any new buy state | Caution or Exit (current) + NDX storm regime | +21.4% | -23.7% | 1.11 | 0.90 | 62% | 59% | 17.13 | 446 | 48% | 43% | +15.8% | +0.0% | 13% | 2% | 6.92 |
| Score top decile | Any new buy state | Exit only | +21.0% | -26.7% | 1.10 | 0.78 | 65% | 58% | 22.48 | 365 | 54% | 44% | +23.6% | +3.9% | 18% | 3% | 10.96 |
| Score top decile | Any new buy state | TCB L2 (de-risk) | +21.4% | -29.6% | 1.16 | 0.72 | 64% | 58% | 22.09 | 398 | 55% | 49% | +20.4% | +6.2% | 18% | 2% | 9.90 |
| Score top decile | Any new buy state | TCB L3 (sell) | +22.4% | -27.5% | 1.19 | 0.81 | 66% | 59% | 22.94 | 391 | 55% | 49% | +23.0% | +6.1% | 19% | 3% | 10.49 |
| Score top decile | Any new buy state | TCB L3 (sell) + NDX storm regime | +21.9% | -20.0% | 1.19 | 1.09 | 62% | 59% | 22.94 | 391 | 55% | 49% | +22.6% | +6.0% | 18% | 3% | 10.49 |
| Score top decile | Any new buy state | Caution/Exit or TCB L2 | +22.6% | -25.4% | 1.15 | 0.89 | 63% | 59% | 15.89 | 469 | 49% | 45% | +13.7% | -0.5% | 12% | 1% | 6.10 |
| Score top decile | Any new buy state | Caution/Exit or TCB L2 + NDX storm regime | +22.2% | -24.7% | 1.14 | 0.90 | 60% | 59% | 15.89 | 469 | 48% | 44% | +13.3% | -0.1% | 11% | 1% | 6.10 |
| Score top decile | Any new buy state | Caution/Exit or score leaves top quintile | +22.6% | -28.7% | 1.12 | 0.79 | 65% | 59% | 14.51 | 449 | 49% | 44% | +13.7% | -0.5% | 10% | 2% | 5.81 |
| Score top decile | Any new buy state | Score leaves top quintile only (no tape exit) | +23.1% | -33.9% | 1.16 | 0.68 | 65% | 61% | 28.10 | 258 | 67% | 52% | +66.9% | +16.0% | 26% | 6% | 18.07 |
| Score top decile | Breakout (new) | Caution or Exit (current) | +24.0% | -27.1% | 1.09 | 0.88 | 64% | 60% | 5.37 | 131 | 49% | 47% | +19.2% | -0.5% | 14% | 2% | 7.43 |
| Score top decile | Breakout (new) | Caution or Exit (current) + NDX storm regime | +23.1% | -30.6% | 1.06 | 0.76 | 61% | 58% | 5.37 | 131 | 47% | 46% | +18.8% | -0.5% | 14% | 2% | 7.43 |
| Score top decile | Breakout (new) | Exit only | +17.7% | -30.9% | 0.90 | 0.57 | 60% | 59% | 7.64 | 124 | 53% | 43% | +22.8% | +3.0% | 21% | 2% | 11.06 |
| Score top decile | Breakout (new) | TCB L2 (de-risk) | +17.5% | -28.4% | 0.95 | 0.62 | 59% | 56% | 7.25 | 128 | 49% | 45% | +22.9% | -0.9% | 17% | 2% | 10.04 |
| Score top decile | Breakout (new) | Caution/Exit or TCB L2 | +19.7% | -40.0% | 0.92 | 0.49 | 60% | 57% | 4.82 | 132 | 45% | 45% | +16.2% | -1.2% | 12% | 1% | 6.43 |
| Score top decile | Breakout (new) | Caution/Exit or TCB L2 + NDX storm regime | +18.7% | -40.0% | 0.89 | 0.47 | 57% | 55% | 4.82 | 132 | 44% | 44% | +15.9% | -1.1% | 11% | 1% | 6.43 |
| Score top decile | Pullback-buy (new) | Caution or Exit (current) | +1.7% | -15.6% | 0.23 | 0.11 | 3% | 35% | 1.00 | 2 | 50% | 50% | +17.5% | +17.5% | 0% | 0% | 5.00 |
| Score top decile | Pullback-buy (new) | Caution or Exit (current) + NDX storm regime | +1.3% | -15.6% | 0.19 | 0.08 | 3% | 35% | 1.00 | 2 | 50% | 50% | +12.8% | +12.8% | 0% | 0% | 5.00 |
| Score top decile | Pullback-buy (new) | Exit only | -0.2% | -32.1% | 0.04 | -0.01 | 3% | 35% | 1.00 | 2 | 50% | 0% | -0.9% | -0.9% | 0% | 0% | 6.50 |
| Score top decile | Pullback-buy (new) | TCB L2 (de-risk) | -0.9% | -24.0% | -0.13 | -0.04 | 1% | 33% | 1.00 | 2 | 50% | 50% | -4.9% | -4.9% | 0% | 0% | 3.00 |
| Score top decile | Pullback-buy (new) | Caution/Exit or TCB L2 | -0.2% | -15.6% | -0.01 | -0.01 | 1% | 33% | 1.00 | 2 | 50% | 50% | -0.6% | -0.6% | 0% | 0% | 2.50 |
| Score top decile | Pullback-buy (new) | Caution/Exit or TCB L2 + NDX storm regime | -0.6% | -15.6% | -0.15 | -0.04 | 1% | 33% | 1.00 | 2 | 50% | 50% | -4.2% | -4.2% | 0% | 0% | 2.50 |
| Score top decile | Breakout or Pullback-buy (new) | Caution or Exit (current) | +24.7% | -27.1% | 1.11 | 0.91 | 64% | 59% | 5.42 | 133 | 49% | 47% | +19.2% | -0.5% | 14% | 2% | 7.39 |
| Score top decile | Breakout or Pullback-buy (new) | Caution or Exit (current) + NDX storm regime | +23.8% | -30.6% | 1.09 | 0.78 | 61% | 58% | 5.42 | 133 | 47% | 46% | +18.7% | -0.5% | 14% | 2% | 7.39 |
| Score top decile | Breakout or Pullback-buy (new) | Exit only | +17.8% | -30.9% | 0.90 | 0.58 | 60% | 59% | 7.72 | 126 | 53% | 42% | +22.4% | +3.0% | 21% | 2% | 10.98 |
| Score top decile | Breakout or Pullback-buy (new) | TCB L2 (de-risk) | +17.5% | -28.4% | 0.95 | 0.62 | 59% | 56% | 7.29 | 130 | 49% | 45% | +22.5% | -0.9% | 17% | 2% | 9.93 |
| Score top decile | Breakout or Pullback-buy (new) | TCB L3 (sell) | +18.0% | -28.4% | 0.98 | 0.63 | 58% | 58% | 7.82 | 129 | 50% | 46% | +24.7% | +0.3% | 19% | 4% | 10.77 |
| Score top decile | Breakout or Pullback-buy (new) | TCB L3 (sell) + NDX storm regime | +17.7% | -23.9% | 0.99 | 0.74 | 56% | 58% | 7.82 | 129 | 50% | 47% | +24.4% | +0.0% | 18% | 3% | 10.77 |
| Score top decile | Breakout or Pullback-buy (new) | Caution/Exit or TCB L2 | +19.9% | -40.0% | 0.92 | 0.50 | 60% | 57% | 4.85 | 134 | 45% | 45% | +16.0% | -1.2% | 12% | 1% | 6.37 |
| Score top decile | Breakout or Pullback-buy (new) | Caution/Exit or TCB L2 + NDX storm regime | +18.7% | -40.0% | 0.89 | 0.47 | 57% | 55% | 4.85 | 134 | 44% | 44% | +15.6% | -1.1% | 11% | 1% | 6.37 |
| Score top decile | Breakout or Pullback-buy (new) | Caution/Exit or score leaves top quintile | +27.1% | -27.1% | 1.14 | 1.00 | 64% | 61% | 4.54 | 133 | 49% | 45% | +18.5% | -0.5% | 11% | 2% | 6.16 |
| Score top decile | Breakout or Pullback-buy (new) | Score leaves top quintile only (no tape exit) | +23.6% | -37.7% | 1.14 | 0.63 | 64% | 59% | 12.07 | 104 | 64% | 50% | +93.5% | +9.5% | 27% | 8% | 18.77 |
| Score top decile | Confirmed trend (entry from non-buy) | Caution or Exit (current) | +25.0% | -20.9% | 1.23 | 1.20 | 66% | 58% | 13.26 | 352 | 51% | 43% | +16.4% | +0.4% | 13% | 2% | 6.79 |
| Score top decile | Confirmed trend (entry from non-buy) | Caution or Exit (current) + NDX storm regime | +23.1% | -21.6% | 1.16 | 1.07 | 62% | 57% | 13.26 | 352 | 49% | 43% | +15.9% | +0.0% | 12% | 2% | 6.79 |
| Score top decile | Confirmed trend (entry from non-buy) | Exit only | +22.2% | -25.1% | 1.14 | 0.88 | 63% | 59% | 18.28 | 296 | 53% | 45% | +24.1% | +3.5% | 19% | 3% | 11.02 |
| Score top decile | Confirmed trend (entry from non-buy) | TCB L2 (de-risk) | +22.3% | -28.4% | 1.18 | 0.79 | 68% | 58% | 17.89 | 318 | 57% | 51% | +20.1% | +6.7% | 20% | 1% | 10.04 |
| Score top decile | Confirmed trend (entry from non-buy) | Caution/Exit or TCB L2 | +24.3% | -21.7% | 1.21 | 1.12 | 62% | 58% | 12.25 | 365 | 50% | 45% | +13.5% | +0.3% | 12% | 1% | 6.00 |
| Score top decile | Confirmed trend (entry from non-buy) | Caution/Exit or TCB L2 + NDX storm regime | +23.1% | -22.8% | 1.16 | 1.01 | 59% | 59% | 12.25 | 365 | 48% | 44% | +13.1% | +0.0% | 12% | 1% | 6.00 |
| Score top decile | Any buy state (enter whenever in one) | Caution or Exit (current) | +25.1% | -23.4% | 1.25 | 1.07 | 66% | 62% | 22.44 | 571 | 52% | 46% | +18.0% | +0.7% | 14% | 2% | 7.13 |
| Score top decile | Any buy state (enter whenever in one) | Caution or Exit (current) + NDX storm regime | +23.8% | -24.9% | 1.20 | 0.95 | 62% | 61% | 22.44 | 571 | 51% | 45% | +17.4% | +0.4% | 13% | 1% | 7.13 |
| Score top decile | Any buy state (enter whenever in one) | Exit only | +22.5% | -28.8% | 1.17 | 0.78 | 67% | 63% | 29.33 | 460 | 57% | 46% | +25.9% | +5.6% | 19% | 2% | 11.48 |
| Score top decile | Any buy state (enter whenever in one) | TCB L2 (de-risk) | +22.2% | -28.2% | 1.21 | 0.79 | 69% | 59% | 29.23 | 548 | 55% | 49% | +21.0% | +5.7% | 18% | 1% | 9.60 |
| Score top decile | Any buy state (enter whenever in one) | Caution/Exit or TCB L2 | +23.4% | -27.7% | 1.20 | 0.85 | 66% | 62% | 21.59 | 648 | 50% | 45% | +14.6% | +0.2% | 12% | 1% | 6.03 |
| Score top decile | Any buy state (enter whenever in one) | Caution/Exit or TCB L2 + NDX storm regime | +23.0% | -21.8% | 1.19 | 1.05 | 62% | 61% | 21.59 | 648 | 50% | 45% | +14.1% | +0.0% | 11% | 1% | 6.03 |
| Score top quintile | Any new buy state | Caution or Exit (current) | +21.2% | -27.4% | 1.15 | 0.78 | 67% | 62% | 32.64 | 870 | 49% | 41% | +14.5% | -0.5% | 11% | 1% | 6.76 |
| Score top quintile | Any new buy state | Caution or Exit (current) + NDX storm regime | +20.5% | -20.5% | 1.14 | 1.00 | 63% | 62% | 32.64 | 870 | 48% | 41% | +13.9% | -0.2% | 11% | 1% | 6.76 |
| Score top quintile | Any new buy state | Caution/Exit or TCB L2 | +18.9% | -30.3% | 1.08 | 0.62 | 64% | 58% | 30.21 | 914 | 49% | 42% | +10.9% | -0.5% | 9% | 1% | 5.95 |
| Score top quintile | Any new buy state | Caution/Exit or TCB L2 + NDX storm regime | +19.2% | -21.3% | 1.11 | 0.90 | 61% | 58% | 30.21 | 914 | 48% | 41% | +10.7% | -0.3% | 9% | 0% | 5.95 |
| Score top quintile | Breakout or Pullback-buy (new) | Caution or Exit (current) | +22.0% | -26.5% | 1.14 | 0.83 | 62% | 61% | 10.95 | 264 | 55% | 45% | +17.0% | +2.2% | 12% | 1% | 7.51 |
| Score top quintile | Breakout or Pullback-buy (new) | Caution or Exit (current) + NDX storm regime | +20.6% | -21.4% | 1.11 | 0.96 | 59% | 61% | 10.95 | 264 | 53% | 45% | +16.1% | +0.9% | 12% | 1% | 7.51 |
| Score top quintile | Breakout or Pullback-buy (new) | Caution/Exit or TCB L2 | +20.0% | -27.7% | 1.04 | 0.72 | 61% | 58% | 9.65 | 265 | 52% | 44% | +13.6% | +0.7% | 10% | 0% | 6.57 |
| Score top quintile | Breakout or Pullback-buy (new) | Caution/Exit or TCB L2 + NDX storm regime | +18.4% | -25.8% | 0.99 | 0.71 | 57% | 57% | 9.65 | 265 | 51% | 44% | +13.0% | +0.5% | 9% | 0% | 6.57 |
| Inflection list | Any new buy state | Caution or Exit (current) | +22.9% | -21.8% | 1.33 | 1.05 | 66% | 68% | 71.30 | 1805 | 53% | 43% | +15.2% | +1.5% | 11% | 1% | 7.16 |
| Inflection list | Any new buy state | Caution or Exit (current) + NDX storm regime | +22.2% | -19.7% | 1.33 | 1.13 | 62% | 66% | 71.30 | 1805 | 53% | 44% | +14.9% | +1.3% | 10% | 1% | 7.16 |
| Inflection list | Any new buy state | Caution/Exit or TCB L2 | +20.6% | -21.9% | 1.26 | 0.94 | 64% | 65% | 66.64 | 1863 | 52% | 43% | +13.0% | +1.2% | 9% | 1% | 6.46 |
| Inflection list | Any new buy state | Caution/Exit or TCB L2 + NDX storm regime | +20.2% | -19.3% | 1.29 | 1.05 | 61% | 64% | 66.64 | 1863 | 52% | 44% | +12.9% | +0.9% | 9% | 1% | 6.46 |
| Inflection list | Breakout or Pullback-buy (new) | Caution or Exit (current) | +22.5% | -24.0% | 1.26 | 0.94 | 66% | 66% | 21.64 | 503 | 57% | 47% | +17.0% | +3.6% | 12% | 1% | 7.77 |
| Inflection list | Breakout or Pullback-buy (new) | Caution or Exit (current) + NDX storm regime | +22.2% | -18.1% | 1.28 | 1.23 | 61% | 64% | 21.64 | 503 | 57% | 47% | +16.6% | +3.0% | 12% | 1% | 7.77 |
| Inflection list | Breakout or Pullback-buy (new) | Caution/Exit or TCB L2 | +21.4% | -24.0% | 1.23 | 0.89 | 63% | 62% | 19.68 | 505 | 55% | 46% | +14.2% | +2.9% | 11% | 1% | 7.01 |
| Inflection list | Breakout or Pullback-buy (new) | Caution/Exit or TCB L2 + NDX storm regime | +21.0% | -18.7% | 1.25 | 1.12 | 58% | 60% | 19.68 | 505 | 55% | 47% | +13.9% | +2.9% | 10% | 1% | 7.01 |
| Score top decile | Monthly filter: top decile ∩ buy state (reference) | monthly re-selection | +24.9% | -27.4% | 1.19 | 0.91 | 66% | 59% | 13.73 |  |  |  |  |  |  |  |  |
| Score top decile | Monthly filter: top decile ∩ buy state (reference) | monthly re-selection + NDX storm regime | +23.9% | -24.8% | 1.16 | 0.96 | 62% | 58% | 13.73 |  |  |  |  |  |  |  |  |
| Score top decile | Monthly filter: top decile, any state (reference) | monthly re-selection | +26.4% | -31.6% | 1.30 | 0.83 | 68% | 62% | 32.43 |  |  |  |  |  |  |  |  |
| Score top decile | Monthly filter: top decile, any state (reference) | monthly re-selection + NDX storm regime | +25.3% | -19.8% | 1.32 | 1.28 | 63% | 61% | 32.43 |  |  |  |  |  |  |  |  |
|  | S&P 500 |  | +12.4% | -24.8% | 0.91 | 0.50 | 66% | 0% |  |  |  |  |  |  |  |  |  |
|  | S&P 500 + NDX storm regime |  | +12.3% | -19.1% | 0.99 | 0.64 | 63% | 41% |  |  |  |  |  |  |  |  |  |

## B. Weights — is 20/15/15/10/15/10 the right vector?

**Rule (Raul, 31 Dec 2026): maximise CAGR subject to max drawdown no worse than -30% — overall and in each half of the sample; lower drawdown preferred.** 300 random weight vectors, 27 structured ones and 180 refinements around the best feasible ones; the event-driven structure is scored for the structured vectors and a shortlist of 56. 'NDX storm-warning regime' = Raul's locked NDX strategy exposure (clip 0–1) applied day by day. Weights are level / durability / profitability / ROIC / earnings quality / balance sheet, shares of 100. Estimate revisions are not in the backtest. Half A = before 2019-06-30, half B = after. 180 months.


**Winner under the rule, by structure:**

| Structure | Feasible vectors | Winner | Weights | CAGR | MaxDD | CAGR A / B | MaxDD A / B | Neighbours feasible | Neighbours CAGR mean | Current weights: CAGR | Current weights: MaxDD |
|---|---|---|---|---:|---:|---|---|---:|---:|---:|---:|
| Monthly re-selection (weights only) | 278 of 507 | refined from Growth only (level+durability) #12 | 44/48/0/0/6/2 | +36.3% | -26.3% | +32.1% / +40.7% | -17.7% / -26.3% | 81% | +34.3% | +24.8% | -27.4% |
| Monthly re-selection + NDX storm-warning regime | 387 of 507 | refined from Growth only (level+durability) #12 | 44/48/0/0/6/2 | +32.7% | -29.6% | +31.6% / +33.8% | -17.7% / -29.6% | 22% | +31.5% | +23.8% | -26.3% |
| Event-driven email rule (new buy state → Caution/Exit) | 76 of 83 | refined from Growth only (level+durability) #28 | 50/46/0/0/4/0 | +33.5% | -24.4% | +31.7% / +35.4% | -17.9% / -24.4% | 100% | +31.6% | +22.9% | -24.1% |
| Event-driven email rule + NDX storm-warning regime | 81 of 83 | refined from Growth only (level+durability) #13 | 50/50/0/0/0/0 | +30.0% | -24.7% | +31.1% / +28.9% | -19.4% / -24.7% | 100% | +28.7% | +21.4% | -24.1% |

_Neighbours = vectors within 20 points of the winner (flat-hill check: a robust optimum has feasible neighbours with similar CAGR)._


Range across all vectors (monthly, weights only): CAGR +16.4% … +36.3%; max DD -49.5% … -19.0%. Current weights sit at the 79th percentile on CAGR and the 56th on drawdown among the random vectors.


**Monthly re-selection (weights only) — top 8 by CAGR among vectors that respect the cap:**

| name | CAGR | MaxDD | CAGR_A | CAGR_B | MaxDD_A | MaxDD_B | 12M beat S&P | P(-30%) | w_growth_level | w_growth_durability | w_profitability | w_returns_on_capital | w_earnings_quality | w_balance_sheet |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| refined from Growth only (level+durability) #12 | +36.3% | -26.3% | +32.1% | +40.7% | -17.7% | -26.3% | 59% | 10% | 44% | 48% | 0% | 0% | 6% | 2% |
| refined from Growth only (level+durability) #10 | +36.2% | -25.2% | +30.9% | +41.7% | -17.6% | -25.2% | 59% | 10% | 53% | 43% | 1% | 0% | 3% | 0% |
| refined from Growth only (level+durability) #22 | +36.1% | -27.4% | +32.4% | +40.0% | -17.7% | -27.4% | 59% | 10% | 41% | 54% | 0% | 0% | 5% | 0% |
| refined from Growth only (level+durability) #28 | +35.9% | -26.4% | +31.9% | +40.0% | -17.5% | -26.4% | 59% | 10% | 50% | 46% | 0% | 0% | 4% | 0% |
| refined from Growth only (level+durability) #3 | +35.8% | -24.8% | +30.7% | +41.2% | -17.6% | -24.8% | 59% | 10% | 52% | 45% | 1% | 0% | 2% | 0% |
| refined from Growth only (level+durability) #6 | +35.0% | -28.4% | +32.4% | +37.7% | -18.0% | -28.4% | 59% | 10% | 46% | 51% | 0% | 3% | 0% | 0% |
| refined from Growth only (level+durability) #24 | +34.9% | -27.5% | +31.9% | +38.0% | -17.7% | -27.5% | 59% | 10% | 46% | 48% | 0% | 2% | 3% | 2% |
| refined from Growth only (level+durability) #25 | +34.9% | -27.5% | +32.2% | +37.6% | -18.0% | -27.5% | 59% | 10% | 50% | 45% | 0% | 0% | 0% | 5% |

**Monthly re-selection + NDX storm-warning regime — top 8 by CAGR among vectors that respect the cap:**

| name | CAGR_brk | MaxDD_brk | CAGR_A_brk | CAGR_B_brk | MaxDD_A_brk | MaxDD_B_brk | 12M beat S&P | P(-30%) | w_growth_level | w_growth_durability | w_profitability | w_returns_on_capital | w_earnings_quality | w_balance_sheet |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| refined from Growth only (level+durability) #12 | +32.7% | -29.6% | +31.6% | +33.8% | -17.7% | -29.6% | 59% | 10% | 44% | 48% | 0% | 0% | 6% | 2% |
| refined from Growth only (level+durability) #7 | +32.7% | -29.6% | +31.4% | +33.9% | -17.7% | -29.6% | 59% | 10% | 43% | 48% | 2% | 1% | 5% | 1% |
| refined from Growth only (level+durability) #28 | +32.1% | -29.7% | +31.4% | +32.8% | -17.5% | -29.7% | 59% | 10% | 50% | 46% | 0% | 0% | 4% | 0% |
| refined from Growth only (level+durability) #10 | +32.0% | -28.5% | +30.5% | +33.5% | -17.6% | -28.5% | 59% | 10% | 53% | 43% | 1% | 0% | 3% | 0% |
| refined from Growth only (level+durability) #1 | +31.8% | -29.7% | +31.2% | +32.4% | -17.7% | -29.7% | 59% | 10% | 50% | 45% | 0% | 2% | 3% | 0% |
| refined from Growth only (level+durability) #3 | +31.7% | -27.8% | +30.3% | +33.1% | -17.6% | -27.8% | 59% | 10% | 52% | 45% | 1% | 0% | 2% | 0% |
| refined from Growth only (level+durability) #11 | +31.4% | -29.0% | +30.7% | +32.0% | -18.0% | -29.0% | 59% | 10% | 48% | 50% | 2% | 0% | 0% | 0% |
| refined from random 294 #26 | +31.0% | -27.8% | +28.9% | +33.1% | -18.3% | -27.8% | 59% | 9% | 30% | 49% | 11% | 0% | 10% | 0% |

**Event-driven email rule (new buy state → Caution/Exit) — top 8 by CAGR among vectors that respect the cap:**

| name | CAGR_ev | MaxDD_ev | CAGR_A_ev | CAGR_B_ev | MaxDD_A_ev | MaxDD_B_ev | 12M beat S&P | P(-30%) | w_growth_level | w_growth_durability | w_profitability | w_returns_on_capital | w_earnings_quality | w_balance_sheet |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| refined from Growth only (level+durability) #28 | +33.5% | -24.4% | +31.7% | +35.4% | -17.9% | -24.4% | 59% | 10% | 50% | 46% | 0% | 0% | 4% | 0% |
| refined from Growth only (level+durability) #10 | +33.3% | -24.4% | +31.2% | +35.4% | -17.9% | -24.4% | 59% | 10% | 53% | 43% | 1% | 0% | 3% | 0% |
| refined from Growth only (level+durability) #3 | +33.1% | -24.4% | +31.3% | +34.9% | -17.9% | -24.4% | 59% | 10% | 52% | 45% | 1% | 0% | 2% | 0% |
| refined from Growth only (level+durability) #13 | +32.9% | -24.4% | +31.4% | +34.5% | -17.6% | -24.4% | 59% | 10% | 50% | 50% | 0% | 0% | 0% | 0% |
| refined from Growth only (level+durability) #4 | +32.8% | -24.3% | +31.6% | +34.0% | -17.1% | -24.3% | 59% | 10% | 47% | 45% | 0% | 0% | 7% | 0% |
| Growth only (level+durability) | +32.7% | -24.4% | +31.1% | +34.3% | -17.6% | -24.4% | 59% | 10% | 50% | 50% | 0% | 0% | 0% | 0% |
| refined from Growth only (level+durability) #9 | +32.6% | -25.3% | +31.1% | +34.1% | -17.2% | -25.3% | 59% | 9% | 48% | 41% | 1% | 1% | 8% | 1% |
| refined from random 294 #24 | +32.5% | -23.8% | +30.9% | +34.0% | -18.4% | -23.8% | 59% | 9% | 31% | 48% | 9% | 0% | 11% | 1% |

**Event-driven email rule + NDX storm-warning regime — top 8 by CAGR among vectors that respect the cap:**

| name | CAGR_evb | MaxDD_evb | CAGR_A_evb | CAGR_B_evb | MaxDD_A_evb | MaxDD_B_evb | 12M beat S&P | P(-30%) | w_growth_level | w_growth_durability | w_profitability | w_returns_on_capital | w_earnings_quality | w_balance_sheet |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| refined from Growth only (level+durability) #13 | +30.0% | -24.7% | +31.1% | +28.9% | -19.4% | -24.7% | 59% | 10% | 50% | 50% | 0% | 0% | 0% | 0% |
| refined from Growth only (level+durability) #28 | +29.8% | -24.9% | +31.3% | +28.4% | -19.2% | -24.9% | 59% | 10% | 50% | 46% | 0% | 0% | 4% | 0% |
| Growth only (level+durability) | +29.7% | -24.7% | +30.8% | +28.7% | -19.4% | -24.7% | 59% | 10% | 50% | 50% | 0% | 0% | 0% | 0% |
| refined from Growth only (level+durability) #18 | +29.6% | -24.7% | +30.9% | +28.4% | -19.2% | -24.7% | 59% | 10% | 48% | 50% | 0% | 1% | 1% | 0% |
| refined from Growth only (level+durability) #10 | +29.6% | -24.3% | +30.8% | +28.4% | -19.2% | -24.3% | 59% | 10% | 53% | 43% | 1% | 0% | 3% | 0% |
| refined from Growth only (level+durability) #3 | +29.4% | -24.3% | +30.9% | +27.9% | -19.2% | -24.3% | 59% | 10% | 52% | 45% | 1% | 0% | 2% | 0% |
| refined from Growth only (level+durability) #4 | +29.1% | -24.8% | +31.3% | +27.0% | -19.2% | -24.8% | 59% | 10% | 47% | 45% | 0% | 0% | 7% | 0% |
| refined from Growth only (level+durability) #29 | +29.0% | -25.6% | +30.7% | +27.3% | -19.2% | -25.6% | 59% | 10% | 47% | 45% | 1% | 1% | 6% | 0% |

**Structured vectors and the proposed candidates, all four structures** (CAGR / max DD):

| name | weights | Monthly | Monthly + regime | Event-driven | Event-driven + regime | Meets cap (ev + regime) | Win rate (ev + regime) | Trades (ev) |
|---|---|---|---|---|---|---|---:|---:|
| Growth only (level+durability) | 50/50/0/0/0/0 | +34.3% / -28.1% | +31.6% / -31.2% | +32.7% / -24.4% | +29.7% / -24.7% | yes | 51% | 437 |
| Best under cap (2007 run): 16/65/6/0/12/1 | 16/65/6/0/12/1 | +30.5% / -38.0% | +28.9% / -26.8% | +30.5% / -23.8% | +27.2% / -26.1% | yes | 52% | 444 |
| Growth + earnings quality | 33/33/0/0/33/0 | +29.1% / -49.5% | +29.2% / -32.1% | +30.2% / -27.8% | +27.0% / -31.6% | no | 49% | 471 |
| Only growth_level | 100/0/0/0/0/0 | +31.8% / -31.7% | +31.2% / -34.4% | +27.0% / -39.6% | +27.0% / -29.3% | yes | 52% | 424 |
| Only growth_durability | 0/100/0/0/0/0 | +29.9% / -24.4% | +26.1% / -28.1% | +28.6% / -22.9% | +26.4% / -22.7% | yes | 50% | 439 |
| Proposed 30/30/10/0/20/10 | 30/30/10/0/20/10 | +32.2% / -34.8% | +29.1% / -28.5% | +29.1% / -24.8% | +25.8% / -26.7% | yes | 49% | 461 |
| Durability-heavy 20/40/10/0/20/10 | 20/40/10/0/20/10 | +29.0% / -34.0% | +26.2% / -28.7% | +28.0% / -24.9% | +24.7% / -27.6% | yes | 49% | 460 |
| Durability-led, all six: 15/50/10/5/15/5 | 15/50/10/5/15/5 | +28.5% / -32.6% | +26.4% / -30.2% | +27.8% / -25.6% | +24.6% / -26.2% | yes | 50% | 455 |
| All-six floor 5: 22/35/24/6/7/6 | 22/35/24/6/7/6 | +27.1% / -31.0% | +25.8% / -27.6% | +25.2% / -28.6% | +24.0% / -21.4% | yes | 48% | 450 |
| All-six, durability 45: 20/45/10/5/10/10 | 20/45/10/5/10/10 | +26.1% / -32.5% | +24.6% / -32.4% | +25.8% / -27.6% | +23.4% / -27.6% | yes | 49% | 458 |
| All-six, durability tilt: 20/40/10/5/15/10 | 20/40/10/5/15/10 | +26.5% / -32.5% | +24.7% / -30.4% | +25.6% / -27.3% | +23.4% / -24.4% | yes | 49% | 456 |
| All-six, growth tilt: 30/30/10/5/15/10 | 30/30/10/5/15/10 | +27.8% / -34.8% | +25.8% / -29.3% | +25.3% / -27.4% | +22.7% / -24.4% | yes | 47% | 453 |
| All-six, EQ-heavy: 34/11/7/11/23/13 | 34/11/7/11/23/13 | +25.4% / -30.1% | +24.5% / -26.3% | +24.5% / -20.9% | +22.6% / -22.4% | yes | 50% | 467 |
| Current without earnings quality | 29/21/21/14/0/14 | +23.5% / -30.3% | +22.2% / -26.5% | +22.9% / -30.3% | +22.3% / -21.2% | yes | 48% | 446 |
| Current (20/15/15/10/15/10) | 24/18/18/12/18/12 | +24.8% / -27.4% | +23.8% / -26.3% | +22.9% / -24.1% | +21.4% / -24.1% | yes | 48% | 471 |
| All-six floor 8: 20/23/21/11/13/11 | 20/23/21/11/13/11 | +24.5% / -29.5% | +23.6% / -25.4% | +23.0% / -22.2% | +21.3% / -22.2% | yes | 47% | 468 |
| Only earnings_quality | 0/0/0/0/100/0 | +24.0% / -30.2% | +22.0% / -28.5% | +22.9% / -27.6% | +21.0% / -28.7% | yes | 51% | 482 |
| All-six, floor 10: 25/25/10/10/20/10 | 25/25/10/10/20/10 | +23.5% / -33.0% | +22.3% / -28.9% | +22.4% / -26.9% | +20.9% / -24.6% | yes | 47% | 462 |
| Current, growth doubled | 33/25/12/8/12/8 | +24.7% / -36.9% | +24.3% / -27.8% | +21.2% / -31.9% | +20.7% / -26.0% | yes | 46% | 450 |
| Equal weights | 17/17/17/17/17/17 | +21.2% / -24.1% | +19.6% / -23.9% | +22.1% / -22.2% | +20.6% / -24.2% | yes | 49% | 465 |
| Proposed-lite 25/25/15/5/20/10 | 25/25/15/5/20/10 | +22.9% / -32.1% | +22.0% / -29.9% | +21.2% / -31.5% | +20.5% / -27.6% | yes | 47% | 460 |
| Proposed, ROIC kept 30/25/10/5/20/10 | 30/25/10/5/20/10 | +24.6% / -37.5% | +23.2% / -29.9% | +22.4% / -27.7% | +20.5% / -26.5% | yes | 48% | 470 |
| Current, quality doubled | 17/12/25/17/12/17 | +22.4% / -24.8% | +20.3% / -26.7% | +21.0% / -21.5% | +19.3% / -24.5% | yes | 49% | 467 |
| Only balance_sheet | 0/0/0/0/0/100 | +19.8% / -22.5% | +18.4% / -23.0% | +19.8% / -20.8% | +18.4% / -21.7% | yes | 53% | 428 |
| Only profitability | 0/0/100/0/0/0 | +19.1% / -24.0% | +17.5% / -19.1% | +16.8% / -33.7% | +17.5% / -19.8% | yes | 49% | 452 |
| Quality only (profit+ROIC+balance) | 0/0/33/33/0/33 | +16.8% / -22.5% | +15.4% / -20.7% | +17.1% / -25.6% | +16.9% / -20.7% | yes | 50% | 406 |
| Only returns_on_capital | 0/0/0/100/0/0 | +19.3% / -24.5% | +17.5% / -29.8% | +15.8% / -24.5% | +14.3% / -26.3% | yes | 52% | 386 |

**Calendar years — recommended structure (event-driven + NDX storm-warning regime): winner vs current weights, and today's monthly rule, vs S&P:**

| Year | Winner (ev + regime) | Current weights (ev + regime) | Current weights, monthly, no regime | S&P 500 | Months |
|---|---:|---:|---:|---:|---:|
| 2012 | +9.5% | +8.8% | -2.0% | +13.4% | 12 |
| 2013 | +56.4% | +50.0% | +54.5% | +29.6% | 12 |
| 2014 | +28.0% | +24.2% | +28.6% | +11.4% | 12 |
| 2015 | +15.1% | -2.0% | +4.0% | -0.7% | 12 |
| 2016 | +3.3% | +3.3% | +4.8% | +9.5% | 12 |
| 2017 | +61.5% | +50.4% | +50.3% | +19.4% | 12 |
| 2018 | +25.4% | +5.9% | +12.1% | -6.2% | 12 |
| 2019 | +58.2% | +36.9% | +41.2% | +28.9% | 12 |
| 2020 | +90.7% | +51.8% | +54.6% | +16.3% | 12 |
| 2021 | +27.0% | +35.4% | +35.5% | +26.9% | 12 |
| 2022 | -17.6% | -14.3% | -23.2% | -19.4% | 12 |
| 2023 | +37.1% | +28.1% | +39.7% | +24.2% | 12 |
| 2024 | +46.9% | +38.1% | +45.5% | +23.3% | 12 |
| 2025 | +25.0% | +17.4% | +36.3% | +16.4% | 12 |
| 2026 | +21.6% | +11.5% | +23.6% | +5.6% | 12 |

Years ahead of the S&P (full years): Winner (ev + regime) 13 of 15, Current weights (ev + regime) 12 of 15, Current weights, monthly, no regime 12 of 15.


**Which sub-scores move the outcome** (Spearman correlation of a sub-score's weight with the outcome across the random vectors, monthly structure; positive = more weight helps):

| Sub-score | vs CAGR | vs MaxDD (shallower) | vs beat rate | vs P(−30%) (fewer) |
|---|---:|---:|---:|---:|
| growth_level | 0.32 | -0.42 | 0.27 | -0.41 |
| growth_durability | 0.42 | -0.22 | -0.11 | -0.58 |
| profitability | 0.05 | -0.03 | -0.55 | -0.11 |
| returns_on_capital | -0.36 | 0.36 | -0.20 | 0.46 |
| earnings_quality | 0.18 | -0.01 | 0.42 | 0.08 |
| balance_sheet | -0.57 | 0.48 | 0.27 | 0.49 |

## C. Exclusions — what the banks, insurers, REITs, energy, utilities and commodity names would have done

Every name with fundamentals was scored a second time with the sector/industry exclusions switched off (size and history gates kept). 'In top decile (no exclusions)' = the excluded names that would have ranked in the top decile.

| Group | Names per month (excluded) | Share of months-rows in top decile | n | 12M excess mean | 12M excess median | 12M beat S&P | P(+50%) | P(-30%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Utilities | 27.90 | 1% | 47 | +4.7% | -5.7% | 40% | 11% | 2% |
| Energy | 20.79 | 11% | 381 | +4.6% | -3.2% | 46% | 19% | 11% |
| REITs / real estate | 19.15 | 5% | 182 | +0.4% | -0.4% | 48% | 2% | 1% |
| Metals & mining | 8.04 | 10% | 114 | +6.1% | -1.3% | 48% | 22% | 11% |
| Other excluded industry | 3.00 | 0% | 0 |  |  |  |  |  |
| Airlines | 2.00 | 0% | 0 |  |  |  |  |  |
| Tobacco | 2.00 | 1% | 2 | +1.7% | +1.7% | 50% | 0% | 0% |
| Chemicals | 1.46 | 7% | 19 | +29.6% | +30.8% | 100% | 42% | 0% |
| Agricultural inputs | 1.00 | 22% | 32 | -15.6% | -19.8% | 19% | 0% | 3% |
| Included names in the top decile (current rule) |  |  | 5420 | +14.2% | +7.7% | 59% | 23% | 7% |
| All excluded names that would rank top decile | 85.35 | 5% | 777 | +3.6% | -2.0% | 47% | 15% | 7% |

**Portfolios:**

| Portfolio | CAGR | MaxDD | Sharpe | Hit months | Avg names | Share excluded-group names |
|---|---:|---:|---:|---:|---:|---:|
| Top decile ∩ buy state — exclusions ON (current) | +24.9% | -27.4% | 1.19 | 66% | 13.73 | 0% |
| Top decile ∩ buy state — exclusions OFF | +25.4% | -23.0% | 1.26 | 66% | 18.64 | 9% |
| Top decile, any state — exclusions ON | +26.4% | -31.6% | 1.30 | 68% | 32.43 | 0% |
| Top decile, any state — exclusions OFF | +24.9% | -24.5% | 1.34 | 67% | 45.64 | 10% |

## D. Circuit breaker — Raul's Tape Circuit Breaker (TCB-lite) as exit and as regime filter

TCB-lite per stock: shock (≤ −8% / −3σ day in 15 sessions), drawdown ≤ −20% from the 250-day high, distribution (≥4 heavy-volume down days in 20), trend break (close < SMA50, SMA50 falling, SMA20 < SMA50); L2 = three components or shock+drawdown or ≤ −30%; L3 = L2 with trend break or stop-out; ratchets up, resets after 10 closes above SMA50 inside −15%. BREAKING and Distribution v2 are not replicated.

**Monthly re-selection with the breaker as an extra filter:**

| Portfolio | CAGR | MaxDD | Sharpe | Calmar | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Top decile ∩ buy state (current) | +24.9% | -27.4% | 1.19 | 0.91 | 66% | 13.73 |
| … and TCB < L2 | +24.8% | -26.4% | 1.19 | 0.94 | 65% | 13.37 |
| … and TCB < L3 | +25.0% | -25.2% | 1.19 | 0.99 | 64% | 13.48 |
| Top decile, not Caution/Exit (hold through Base) | +26.7% | -25.7% | 1.26 | 1.04 | 68% | 19.56 |
| Top decile, TCB < L2 instead of the states | +24.8% | -31.2% | 1.26 | 0.80 | 67% | 22.49 |
| Top decile, TCB < L3 instead of the states | +25.0% | -31.7% | 1.26 | 0.79 | 68% | 22.88 |
| Top decile, not Caution/Exit and TCB < L2 | +24.6% | -25.5% | 1.21 | 0.96 | 66% | 18.31 |

(The position-level comparison — exit on Caution/Exit vs TCB L2 vs TCB L3 vs both — is in table A2 above.)


**Market-level breaker (whole portfolio to cash while the index breaker is on; the NDX storm-warning rows apply Raul's strategy exposure day by day):**

| Portfolio | Regime rule | CAGR | MaxDD | Sharpe | Hit months | Months in cash |
|---|---|---:|---:|---:|---:|---:|
| Top decile ∩ buy state | none | +24.9% | -27.4% | 1.19 | 66% | 0 |
| Top decile ∩ buy state | S&P TCB ≥ L2 → cash | +21.4% | -27.4% | 1.08 | 63% | 6 |
| Top decile ∩ buy state | S&P TCB ≥ L3 → cash | +21.4% | -27.4% | 1.08 | 63% | 6 |
| Top decile ∩ buy state | S&P below 200-DMA → cash | +17.7% | -26.6% | 1.01 | 56% | 28 |
| S&P 500 | none | +12.4% | -24.8% | 0.91 | 66% | 0 |
| S&P 500 | S&P TCB ≥ L2 → cash | +10.7% | -24.8% | 0.85 | 63% | 6 |
| S&P 500 | S&P TCB ≥ L3 → cash | +10.7% | -24.8% | 0.85 | 63% | 6 |
| S&P 500 | S&P below 200-DMA → cash | +8.5% | -23.3% | 0.83 | 56% | 28 |
| Event-driven: new buy state → Caution/Exit | none | +22.7% | -23.8% | 1.16 | 64% | 0 |
| Event-driven: new buy state → Caution/Exit | S&P TCB ≥ L2 → cash | +19.3% | -23.8% | 1.06 | 62% | 6 |
| Event-driven: new buy state → Caution/Exit | S&P TCB ≥ L3 → cash | +19.3% | -23.8% | 1.06 | 62% | 6 |
| Event-driven: new buy state → Caution/Exit | S&P below 200-DMA → cash | +15.1% | -26.4% | 0.96 | 54% | 28 |
| Top decile ∩ buy state | NDX storm-warning strategy exposure, applied daily | +23.9% | -24.8% | 1.16 | 62% | 14 |
| S&P 500 | NDX storm-warning strategy exposure, applied daily | +12.3% | -19.1% | 0.99 | 63% | 14 |
| Event-driven: new buy state → Caution/Exit | NDX storm-warning strategy exposure, applied daily | +21.4% | -23.7% | 1.11 | 62% | 14 |
| Top decile ∩ buy state | NDX storm-warning, all-or-nothing, applied daily | +24.4% | -23.3% | 1.18 | 62% | 14 |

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

## F. Financials lane — banks, insurers, brokers scored on growth, beats, returns on capital and dilution

Names scored in the lane: 43 per month-end on average; 2.1 in the top decile and a buy state.

**Per pick, 12 months, no exit rule:**

| Selection | n | 12M excess mean | 12M excess median | 12M beat S&P | P(+50%) | P(+100%) | P(-30%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lane, all scored (base rate) | 7235 | +4.6% | +2.7% | 56% | 11% | 1% | 3% |
| Lane top quintile | 1535 | +5.3% | +3.6% | 56% | 11% | 2% | 3% |
| Lane top decile | 795 | +5.8% | +1.9% | 54% | 12% | 3% | 3% |
| Lane top decile ∩ buy state | 283 | +2.4% | -0.9% | 48% | 10% | 1% | 4% |
| Lane top quintile ∩ buy state | 512 | +1.9% | +1.0% | 52% | 8% | 1% | 4% |
| Core top decile ∩ buy state (reference) | 2359 | +13.8% | +7.1% | 58% | 21% | 6% | 7% |

**Portfolios:**

| Portfolio | CAGR | MaxDD | Sharpe | Hit months | Avg names | Trades | Win rate | Avg trade | Avg months held |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Lane top decile ∩ buy state | +18.0% | -24.4% | 0.72 | 44% | 2.14 |  |  |  |  |
| Lane top quintile ∩ buy state | +14.6% | -37.1% | 0.72 | 56% | 3.31 |  |  |  |  |
| Lane top decile, not Caution/Exit | +14.8% | -44.3% | 0.67 | 61% | 3.13 |  |  |  |  |
| Lane, all scored, equal weight | +16.7% | -32.4% | 0.97 | 66% | 43.12 |  |  |  |  |
| Core top decile ∩ buy state (reference) | +24.9% | -27.4% | 1.19 | 66% | 13.73 |  |  |  |  |
| Core + lane top deciles ∩ buy state (one portfolio) | +24.1% | -26.1% | 1.19 | 66% | 15.35 |  |  |  |  |
| Event-driven: lane top decile, new buy state → Caution or Exit (current) | +24.2% | -32.2% | 0.86 | 54% | 2.88 | 64 | 50% | +15.2% | 7.28 |
| Event-driven: lane top decile, new buy state → Caution/Exit or TCB L2 | +24.7% | -32.2% | 0.88 | 54% | 2.82 | 65 | 49% | +15.4% | 7.03 |
| Event-driven: lane top decile, new buy state → TCB L3 (sell) | +23.1% | -25.5% | 0.95 | 62% | 6.23 | 47 | 70% | +40.7% | 22.16 |

**Most frequent lane names in the top decile and a buy state:**

| Ticker | Months | First | Last | Avg 12M return |
|---|---:|---|---|---:|
| ACGL | 24 | 2015-07 | 2024-09 | +2.8% |
| BNY | 22 | 2013-02 | 2026-04 | +50.9% |
| LPLA | 22 | 2013-05 | 2025-07 | +1.7% |
| FCNCA | 21 | 2018-04 | 2024-07 | +27.6% |
| NU | 19 | 2023-06 | 2026-01 | +11.5% |
| IBKR | 17 | 2018-01 | 2026-07 | +27.3% |
| PGR | 17 | 2015-10 | 2020-10 | +20.2% |
| ALL | 16 | 2013-02 | 2026-08 | +2.6% |
| EG | 15 | 2012-10 | 2021-05 | +15.1% |
| BAP | 14 | 2012-01 | 2017-02 | +20.8% |
| WRB | 13 | 2012-04 | 2022-12 | +2.4% |
| FUTU | 12 | 2020-05 | 2025-10 | +67.8% |
| CINF | 12 | 2013-11 | 2022-03 | -5.1% |
| SCHW | 10 | 2017-01 | 2018-05 | -5.4% |
| MKL | 9 | 2013-12 | 2023-09 | +4.4% |
| AJG | 7 | 2013-04 | 2016-06 | +11.8% |
| CFG | 6 | 2017-01 | 2018-03 | -7.3% |
| TRV | 6 | 2014-11 | 2017-10 | +6.2% |
| GS | 6 | 2013-09 | 2024-10 | +40.6% |
| HOOD | 5 | 2025-07 | 2025-11 | -25.0% |

## E. Coverage by year

| Year | Tickers with prices | With fundamentals (any status) | Scored | Avg scored per month-end | Avg top decile ∩ buy per month-end |
|---|---:|---:|---:|---:|---:|
| 2011 | 1480 | 409 | 285 | 285.00 | 6.00 |
| 2012 | 1496 | 412 | 288 | 286.17 | 9.58 |
| 2013 | 1515 | 424 | 299 | 293.42 | 14.17 |
| 2014 | 1533 | 431 | 306 | 303.33 | 16.08 |
| 2015 | 1560 | 437 | 311 | 309.58 | 12.33 |
| 2016 | 1595 | 447 | 321 | 317.17 | 9.67 |
| 2017 | 1620 | 454 | 326 | 323.92 | 18.50 |
| 2018 | 1649 | 461 | 333 | 330.00 | 15.25 |
| 2019 | 1680 | 470 | 341 | 336.58 | 11.00 |
| 2020 | 1703 | 482 | 350 | 346.08 | 15.42 |
| 2021 | 1739 | 496 | 361 | 355.00 | 18.08 |
| 2022 | 1777 | 507 | 370 | 366.17 | 5.00 |
| 2023 | 1792 | 510 | 372 | 370.75 | 16.83 |
| 2024 | 1806 | 512 | 374 | 373.17 | 19.75 |
| 2025 | 1820 | 517 | 379 | 377.33 | 14.42 |
| 2026 | 1830 | 521 | 382 | 380.82 | 10.27 |

## G. All-weather test — what each weight mix held going into a crash, how far it fell, and who came back

Crash = NASDAQ-100 close 18%+ below its 2-year high (from the storm-warning regime file); peak = the last high before the trough. 'Holdings at the peak' = the names in the top decile of that weight mix at the last month-end before the peak (any state). Their fall = buy-and-hold from that month-end to the first month-end after the trough (no breaker, no exits: the stocks themselves). 'Back within 12M' = the share of those names whose price, at some month-end within 12 months of the trough, was back above the pre-crash level. '12M from trough' = their buy-and-hold return over the 12 months after the trough month-end. Portfolio rows = the event-driven rule with the breaker over the same 12 months.

**The stocks each mix held at the peak:**

| Episode | Weights | Names held | Median fall | Worst quartile fall | Back within 12M | Median 12M from trough | Mean 12M from trough | Positive 12M | Beat S&P 12M | S&P fall | S&P 12M |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Aug 2018 → Dec 2018 (-23%) | 20/15/15/10/15/10 | 33 | -3.3% | -11.8% | 97% | +43.3% | +50.5% | 97% | 67% | -11.0% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | 50/50/0/0/0/0 | 33 | -2.6% | -13.6% | 97% | +37.3% | +48.0% | 97% | 61% | -11.0% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | 30/30/25/5/5/0 | 33 | +0.6% | -13.2% | 97% | +41.3% | +50.1% | 97% | 67% | -11.0% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | 30/30/20/10/10/0 | 33 | +0.6% | -9.8% | 97% | +41.3% | +48.2% | 97% | 64% | -11.0% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | 35/35/25/2.5/2.5/0 | 33 | +1.3% | -9.7% | 97% | +37.3% | +49.3% | 97% | 64% | -11.0% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | 22/35/24/6/7/6 | 33 | +0.6% | -9.8% | 97% | +37.3% | +47.8% | 97% | 61% | -11.0% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | 0/0/33/33/0/33 | 33 | -3.5% | -9.7% | 85% | +29.9% | +34.1% | 91% | 58% | -11.0% | +28.9% |
| Feb 2020 → Mar 2020 (-28%) | 20/15/15/10/15/10 | 35 | -2.9% | -11.6% | 100% | +71.4% | +82.4% | 97% | 69% | -19.9% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | 50/50/0/0/0/0 | 35 | +1.1% | -6.0% | 100% | +80.3% | +124.8% | 100% | 74% | -19.9% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | 30/30/25/5/5/0 | 35 | +3.9% | -6.3% | 100% | +74.5% | +100.7% | 97% | 71% | -19.9% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | 30/30/20/10/10/0 | 35 | +1.1% | -7.7% | 100% | +68.8% | +95.2% | 97% | 66% | -19.9% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | 35/35/25/2.5/2.5/0 | 35 | +1.1% | -10.0% | 100% | +76.6% | +106.4% | 97% | 71% | -19.9% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | 22/35/24/6/7/6 | 35 | +1.4% | -7.7% | 100% | +68.8% | +92.9% | 97% | 66% | -19.9% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | 0/0/33/33/0/33 | 35 | -6.4% | -13.1% | 100% | +61.9% | +57.7% | 97% | 63% | -19.9% | +53.7% |
| Nov 2021 → Dec 2022 (-36%) | 20/15/15/10/15/10 | 37 | -22.2% | -37.5% | 62% | +58.3% | +61.7% | 92% | 73% | -16.6% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | 50/50/0/0/0/0 | 37 | -46.2% | -67.9% | 41% | +65.1% | +78.5% | 89% | 73% | -16.6% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | 30/30/25/5/5/0 | 37 | -32.6% | -55.2% | 49% | +61.4% | +75.0% | 95% | 81% | -16.6% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | 30/30/20/10/10/0 | 37 | -33.2% | -54.0% | 51% | +65.0% | +77.7% | 97% | 84% | -16.6% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | 35/35/25/2.5/2.5/0 | 37 | -34.8% | -61.1% | 49% | +65.1% | +77.0% | 95% | 81% | -16.6% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | 22/35/24/6/7/6 | 37 | -27.9% | -44.0% | 54% | +61.4% | +72.2% | 95% | 81% | -16.6% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | 0/0/33/33/0/33 | 37 | -2.1% | -20.1% | 68% | +28.7% | +38.7% | 92% | 54% | -16.6% | +24.2% |
| Feb 2025 → Apr 2025 (-23%) | 20/15/15/10/15/10 | 38 | -4.3% | -12.1% | 92% | +21.0% | +47.3% | 66% | 42% | -7.8% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | 50/50/0/0/0/0 | 38 | -4.3% | -15.2% | 84% | +10.7% | +28.9% | 53% | 37% | -7.8% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | 30/30/25/5/5/0 | 38 | -3.7% | -13.0% | 87% | -0.2% | +26.9% | 50% | 29% | -7.8% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | 30/30/20/10/10/0 | 38 | -3.8% | -13.0% | 89% | +13.5% | +31.0% | 55% | 32% | -7.8% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | 35/35/25/2.5/2.5/0 | 38 | -2.0% | -13.0% | 87% | -4.8% | +23.7% | 47% | 26% | -7.8% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | 22/35/24/6/7/6 | 38 | -3.8% | -10.8% | 87% | +7.9% | +28.8% | 53% | 29% | -7.8% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | 0/0/33/33/0/33 | 38 | -0.8% | -8.4% | 89% | +21.5% | +48.0% | 68% | 39% | -7.8% | +29.4% |
| Oct 2026 → Nov 2026 (-20%) | 20/15/15/10/15/10 | 39 | -19.0% | -30.8% | 28% |  |  | 0% |  | -4.0% |  |
| Oct 2026 → Nov 2026 (-20%) | 50/50/0/0/0/0 | 39 | -20.8% | -35.8% | 26% |  |  | 0% |  | -4.0% |  |
| Oct 2026 → Nov 2026 (-20%) | 30/30/25/5/5/0 | 39 | -20.8% | -33.2% | 28% |  |  | 0% |  | -4.0% |  |
| Oct 2026 → Nov 2026 (-20%) | 30/30/20/10/10/0 | 39 | -19.0% | -30.8% | 36% |  |  | 0% |  | -4.0% |  |
| Oct 2026 → Nov 2026 (-20%) | 35/35/25/2.5/2.5/0 | 39 | -20.8% | -29.8% | 28% |  |  | 0% |  | -4.0% |  |
| Oct 2026 → Nov 2026 (-20%) | 22/35/24/6/7/6 | 39 | -12.0% | -32.9% | 36% |  |  | 0% |  | -4.0% |  |
| Oct 2026 → Nov 2026 (-20%) | 0/0/33/33/0/33 | 39 | -0.8% | -14.1% | 46% |  |  | 0% |  | -4.0% |  |

**Average across the crashes (equal weight per crash):**

| Weights | Crashes | Median fall | Back within 12M | Median 12M from trough | Mean 12M from trough | Positive 12M | Beat S&P 12M |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0/0/33/33/0/33 | 5 | -2.7% | 78% | +35.5% | +44.6% | 70% | 53% |
| 20/15/15/10/15/10 | 5 | -10.3% | 76% | +48.5% | +60.5% | 70% | 63% |
| 22/35/24/6/7/6 | 5 | -8.3% | 75% | +43.8% | +60.4% | 68% | 59% |
| 30/30/20/10/10/0 | 5 | -10.9% | 75% | +47.2% | +63.0% | 69% | 61% |
| 30/30/25/5/5/0 | 5 | -10.5% | 72% | +44.3% | +63.2% | 68% | 62% |
| 35/35/25/2.5/2.5/0 | 5 | -11.0% | 72% | +43.6% | +64.1% | 67% | 61% |
| 50/50/0/0/0/0 | 5 | -14.6% | 69% | +48.4% | +70.1% | 68% | 61% |

**The portfolio (event-driven rule) through and after each crash:**

| Episode | Weights | Portfolio in the crash (breaker on) | 12M after trough, breaker on | 12M after trough, no breaker | S&P 12M |
|---|---|---:|---:|---:|---:|
| Aug 2018 → Dec 2018 (-23%) | 20/15/15/10/15/10 | -9.5% | +36.9% | +36.7% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | 50/50/0/0/0/0 | -4.9% | +58.2% | +57.3% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | 30/30/25/5/5/0 | -4.4% | +47.6% | +46.7% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | 30/30/20/10/10/0 | -4.8% | +42.5% | +41.6% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | 35/35/25/2.5/2.5/0 | -6.0% | +48.0% | +47.3% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | 22/35/24/6/7/6 | -4.6% | +43.8% | +43.2% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | 0/0/33/33/0/33 | -7.5% | +27.3% | +26.5% | +28.9% |
| Feb 2020 → Mar 2020 (-28%) | 20/15/15/10/15/10 | -14.7% | +84.6% | +87.6% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | 50/50/0/0/0/0 | -18.0% | +125.4% | +121.5% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | 30/30/25/5/5/0 | -17.9% | +101.0% | +101.3% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | 30/30/20/10/10/0 | -17.8% | +100.9% | +101.1% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | 35/35/25/2.5/2.5/0 | -19.1% | +113.4% | +112.8% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | 22/35/24/6/7/6 | -16.9% | +103.8% | +103.9% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | 0/0/33/33/0/33 | -18.3% | +30.6% | +31.3% | +53.7% |
| Nov 2021 → Dec 2022 (-36%) | 20/15/15/10/15/10 | -11.4% | +28.1% | +39.4% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | 50/50/0/0/0/0 | -23.3% | +35.8% | +44.7% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | 30/30/25/5/5/0 | -17.8% | +28.7% | +44.9% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | 30/30/20/10/10/0 | -16.6% | +26.8% | +42.9% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | 35/35/25/2.5/2.5/0 | -20.9% | +28.5% | +44.7% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | 22/35/24/6/7/6 | -17.3% | +23.1% | +38.8% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | 0/0/33/33/0/33 | -10.6% | +17.1% | +23.3% | +24.2% |
| Feb 2025 → Apr 2025 (-23%) | 20/15/15/10/15/10 | -15.5% | +60.7% | +60.7% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | 50/50/0/0/0/0 | -17.8% | +77.8% | +77.8% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | 30/30/25/5/5/0 | -14.8% | +51.7% | +51.7% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | 30/30/20/10/10/0 | -13.9% | +56.2% | +56.2% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | 35/35/25/2.5/2.5/0 | -14.8% | +53.7% | +53.7% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | 22/35/24/6/7/6 | -13.5% | +54.4% | +54.4% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | 0/0/33/33/0/33 | -9.2% | +49.1% | +49.1% | +29.4% |
| Oct 2026 → Nov 2026 (-20%) | 20/15/15/10/15/10 | -18.4% |  |  |  |
| Oct 2026 → Nov 2026 (-20%) | 50/50/0/0/0/0 | -20.1% |  |  |  |
| Oct 2026 → Nov 2026 (-20%) | 30/30/25/5/5/0 | -18.8% |  |  |  |
| Oct 2026 → Nov 2026 (-20%) | 30/30/20/10/10/0 | -19.5% |  |  |  |
| Oct 2026 → Nov 2026 (-20%) | 35/35/25/2.5/2.5/0 | -20.3% |  |  |  |
| Oct 2026 → Nov 2026 (-20%) | 22/35/24/6/7/6 | -19.1% |  |  |  |
| Oct 2026 → Nov 2026 (-20%) | 0/0/33/33/0/33 | -7.7% |  |  |  |

**Average across the crashes:**

| Weights | Portfolio in the crash (breaker on) | 12M after trough, breaker on | 12M after trough, no breaker |
|---|---:|---:|---:|
| 0/0/33/33/0/33 | -10.7% | +31.0% | +32.6% |
| 20/15/15/10/15/10 | -13.9% | +52.6% | +56.1% |
| 22/35/24/6/7/6 | -14.3% | +56.3% | +60.1% |
| 30/30/20/10/10/0 | -14.5% | +56.6% | +60.4% |
| 30/30/25/5/5/0 | -14.7% | +57.3% | +61.2% |
| 35/35/25/2.5/2.5/0 | -16.2% | +60.9% | +64.6% |
| 50/50/0/0/0/0 | -16.8% | +74.3% | +75.3% |

## Breakdown — weights 50/50/0/0/0/0 (50/50/0/0/0/0), event-driven + storm-warning breaker

CAGR +29.7%, max drawdown -24.7%, Sharpe 1.16, Calmar 1.21, 62% of months positive, 66% of months ahead of the S&P; without the breaker +32.7% / -24.4%; S&P +12.4% / -24.8%. 180 months.

**Calendar years:**

| Year | Strategy | Without breaker | S&P 500 | Months out (breaker) | Months at half | Entries |
|---|---:|---:|---:|---:|---:|---:|
| 2012 | +9.5% | +9.5% | +13.4% | 0 | 0 | 29 |
| 2013 | +56.4% | +56.4% | +29.6% | 0 | 0 | 24 |
| 2014 | +25.8% | +25.8% | +11.4% | 0 | 0 | 34 |
| 2015 | +15.1% | +15.1% | -0.7% | 0 | 0 | 22 |
| 2016 | +3.3% | +3.3% | +9.5% | 0 | 0 | 23 |
| 2017 | +61.5% | +61.5% | +19.4% | 0 | 0 | 24 |
| 2018 | +25.4% | +28.6% | -6.2% | 0 | 0 | 23 |
| 2019 | +58.2% | +57.3% | +28.9% | 0 | 1 | 30 |
| 2020 | +90.7% | +94.3% | +16.3% | 1 | 0 | 41 |
| 2021 | +27.0% | +27.0% | +26.9% | 0 | 0 | 27 |
| 2022 | -17.6% | -9.2% | -19.4% | 11 | 0 | 7 |
| 2023 | +35.8% | +44.7% | +24.2% | 2 | 0 | 50 |
| 2024 | +46.9% | +46.9% | +23.3% | 0 | 0 | 34 |
| 2025 | +25.0% | +32.3% | +16.4% | 0 | 0 | 43 |
| 2026 | +21.6% | +31.9% | +5.6% | 0 | 1 | 26 |

**Drawdowns deeper than 10% (strategy with breaker):**

| Peak (month before) | Trough | Depth | Recovered | Months under water |
|---|---|---:|---|---:|
| 2012-02 | 2012-04 | -12.4% | 2013-02 | 12 |
| 2014-01 | 2014-03 | -10.6% | 2014-07 | 6 |
| 2015-06 | 2016-01 | -17.6% | 2016-06 | 12 |
| 2018-07 | 2018-11 | -19.4% | 2019-02 | 7 |
| 2019-06 | 2019-08 | -15.3% | 2019-10 | 4 |
| 2019-12 | 2020-02 | -18.0% | 2020-04 | 4 |
| 2021-09 | 2023-01 | -24.3% | 2023-11 | 26 |
| 2024-12 | 2025-02 | -18.6% | 2025-05 | 5 |
| 2025-09 | 2026-02 | -16.3% | 2026-03 | 6 |
| 2026-05 | 2026-10 | -24.7% | not yet | 6 |

**Drawdowns deeper than 10% without the breaker (same picks):**

| Peak (month before) | Trough | Depth | Recovered | Months under water |
|---|---|---:|---|---:|
| 2012-02 | 2012-04 | -12.4% | 2013-02 | 12 |
| 2014-01 | 2014-03 | -10.6% | 2014-07 | 6 |
| 2015-06 | 2016-01 | -17.6% | 2016-06 | 12 |
| 2018-07 | 2018-11 | -17.3% | 2019-01 | 6 |
| 2019-06 | 2019-08 | -15.3% | 2019-10 | 4 |
| 2019-12 | 2020-02 | -15.0% | 2020-04 | 4 |
| 2021-09 | 2022-01 | -24.4% | 2023-05 | 20 |
| 2023-06 | 2023-09 | -14.9% | 2023-10 | 4 |
| 2024-12 | 2025-02 | -18.6% | 2025-05 | 5 |
| 2025-09 | 2026-02 | -16.3% | 2026-03 | 6 |
| 2026-05 | 2026-10 | -20.7% | not yet | 6 |

**Breaker periods (exposure below 100% at a month-end; the storm-warning strategy was in cash, short or at the 0.5× ladder step):**

| From (month-end) | To | Months | Exposure | S&P over the period | Picks unprotected would have done |
|---|---|---:|---|---:|---:|
| 2018-12 | 2018-12 | 1 | 50% | +7.9% | +14.7% |
| 2020-03 | 2020-03 | 1 | 0% | +12.7% | +16.8% |
| 2022-01 | 2023-01 | 13 | 0% | -12.1% | +10.1% |
| 2026-11 | open | 1 | 50% | -1.6% | +6.5% |

**Trades:** 437 round trips, win rate 51%, 45% beat the S&P over their holding period, average +20.3%, median +0.5%, 16% gained 50%+, 1% lost 30%+, average holding 6.7 months.


**Best 15 trades:**

| Ticker | Entry | Exit | Months | Return | S&P same period |
|---|---|---|---:|---:|---:|
| SE | 2019-12 | 2021-11 | 23 | +595.3% | +41.4% |
| VIPS | 2013-03 | 2014-12 | 21 | +543.4% | +31.2% |
| XYZ | 2017-01 | 2018-11 | 22 | +377.7% | +21.1% |
| TSLA | 2020-04 | 2021-04 | 12 | +353.7% | +43.6% |
| HTHT | 2015-09 | 2017-11 | 26 | +348.0% | +37.9% |
| TEAM | 2017-04 | 2019-10 | 30 | +241.0% | +27.4% |
| PLTR | 2024-06 | 2025-02 | 8 | +235.3% | +9.0% |
| ANET | 2016-08 | 2018-06 | 22 | +223.2% | +25.2% |
| NFLX | 2016-11 | 2018-09 | 22 | +219.8% | +32.5% |
| FIX | 2025-06 | 2026-08 | 14 | +189.0% | +23.9% |
| XPO | 2016-08 | 2018-07 | 23 | +178.5% | +29.7% |
| TWLO | 2018-03 | 2019-09 | 18 | +175.7% | +12.7% |
| ZM | 2020-04 | 2020-12 | 8 | +149.6% | +29.0% |
| OKTA | 2018-02 | 2019-09 | 19 | +146.9% | +9.7% |
| RBLX | 2024-08 | 2025-10 | 14 | +136.6% | +21.1% |

**Worst 15 trades:**

| Ticker | Entry | Exit | Months | Return | S&P same period |
|---|---|---|---:|---:|---:|
| MU | 2026-09 | 2026-11 | 2 | -39.4% | -4.0% |
| CVNA | 2019-08 | 2020-03 | 7 | -36.3% | -11.7% |
| ALAB | 2026-06 | 2026-07 | 1 | -35.6% | -0.1% |
| AMD | 2026-09 | 2026-11 | 2 | -30.2% | -4.0% |
| DDOG | 2023-07 | 2023-10 | 3 | -30.2% | -8.6% |
| VIPS | 2018-03 | 2018-05 | 2 | -29.7% | +2.4% |
| SMCI | 2025-07 | 2025-08 | 1 | -29.6% | +1.9% |
| RKLB | 2026-05 | 2026-06 | 1 | -29.2% | -1.1% |
| SOFI | 2024-11 | 2025-03 | 4 | -29.1% | -7.0% |
| NOW | 2026-08 | 2026-10 | 2 | -29.0% | -1.4% |
| FTNT | 2020-01 | 2020-04 | 3 | -28.6% | -9.7% |
| NOW | 2015-11 | 2016-01 | 2 | -28.5% | -6.7% |
| MELI | 2012-03 | 2012-05 | 2 | -28.2% | -7.0% |
| RBLX | 2023-07 | 2023-08 | 1 | -27.9% | -1.8% |
| WDAY | 2016-09 | 2016-12 | 3 | -27.9% | +3.3% |

**Where the return comes from (trade return buckets; contribution = sum of trade returns in the bucket, equal-weight basis):**

| Bucket | Trades | Share of trades | Sum of returns |
|---|---:|---:|---:|
| < −30% | 5 | 1% | -171.7% |
| −30…−10% | 119 | 27% | -2025.1% |
| −10…0% | 90 | 21% | -418.4% |
| 0…10% | 52 | 12% | +203.6% |
| 10…30% | 60 | 14% | +1109.3% |
| 30…50% | 43 | 10% | +1738.9% |
| 50…100% | 40 | 9% | +2828.8% |
| > 100% | 28 | 6% | +5607.2% |

**Names held most (months in the portfolio, all trades):**

| Ticker | Trades | Months held | Avg trade | Sum of trade returns |
|---|---:|---:|---:|---:|
| NOW | 12 | 90 | +12.1% | +145.6% |
| META | 8 | 72 | +16.4% | +131.4% |
| AMZN | 7 | 63 | +22.6% | +158.1% |
| TEAM | 5 | 59 | +62.8% | +313.8% |
| ANET | 8 | 58 | +33.5% | +267.9% |
| 0700.HK | 7 | 58 | +28.7% | +200.8% |
| DXCM | 9 | 57 | +24.3% | +218.5% |
| AXON | 9 | 57 | +20.2% | +181.4% |
| CRM | 10 | 57 | +3.2% | +31.9% |
| FTNT | 9 | 56 | +12.7% | +114.3% |
| MELI | 12 | 54 | +4.2% | +50.7% |
| WDAY | 10 | 51 | -3.2% | -31.6% |
| ULTA | 6 | 50 | +3.4% | +20.6% |
| XPO | 5 | 46 | +44.5% | +222.6% |
| TDG | 3 | 46 | +39.7% | +119.0% |
| VEEV | 8 | 44 | +12.5% | +100.1% |
| CRWD | 6 | 43 | +28.7% | +172.0% |
| PANW | 4 | 43 | +46.2% | +185.0% |
| APO | 4 | 42 | +35.8% | +143.2% |
| HTHT | 4 | 42 | +91.5% | +366.1% |
| NTRA | 7 | 41 | +27.4% | +191.5% |
| MDB | 8 | 41 | +6.3% | +50.2% |
| MPWR | 4 | 41 | +18.9% | +75.5% |
| INCY | 4 | 40 | +43.0% | +171.9% |
| CNC | 4 | 40 | +25.1% | +100.5% |

**Open positions at the last month-end (2026-11-30), 9 names:** APH (since 2026-06, -17.1%), CRWD (since 2026-05, +36.4%), INSM (since 2026-11, -0.1%), IOT (since 2026-10, -3.5%), LLY (since 2026-06, +11.8%), NET (since 2026-07, +20.9%), NTRA (since 2026-07, +8.3%), PLTR (since 2026-10, -5.8%), SNOW (since 2026-07, -4.2%)


**Most-held names by year:**

| Year | Names (most months first) |
|---|---|
| 2012 | CMCSA, AAPL, ULTA, PWR, SWKS, JBHT, CRM, 0700.HK |
| 2013 | CMCSA, GOOG, GOOGL, TDG, LVS, URI, INCY, UTHR |
| 2014 | CMCSA, TDG, VIPS, URI, META, 8035.T, PANW, TTWO |
| 2015 | META, ULTA, DHI, EXPE, REGN, INCY, DXCM, CRM |
| 2016 | HTHT, MPWR, AVGO, META, ULTA, VEEV, AMZN, 0700.HK |
| 2017 | MPWR, AVGO, ANET, XPO, NXPI, NFLX, ADBE, XYZ |
| 2018 | TEAM, CNC, FTNT, OKTA, XYZ, AXON, TWLO, ADBE |
| 2019 | TEAM, VEEV, OKTA, TWLO, MDB, DXCM, SE, WDAY |
| 2020 | SE, NOW, OKTA, TEAM, ADBE, AXON, MELI, DXCM |
| 2021 | FTNT, KKR, SE, APO, NOW, TEAM, ZS, NET |
| 2022 | VRTX, REGN, DXCM, ANET, PDD, KKR, APO, ARES |
| 2023 | KLAC, 3711.TW, ANET, IOT, WDAY, CRWD, NOW, PANW |
| 2024 | APO, FIX, ANET, BKNG, NTRA, PWR, TOST, IOT |
| 2025 | PLTR, DASH, RBLX, AVGO, ZS, INSM, FIX, PWR |
| 2026 | LLY, FIX, NVDA, CRWD, PWR, VRT, NTRA, SNDK |

## Breakdown — weights 32/32/26/5/5/0 (30/30/25/5/5/0), event-driven + storm-warning breaker

CAGR +25.5%, max drawdown -23.9%, Sharpe 1.12, Calmar 1.07, 61% of months positive, 63% of months ahead of the S&P; without the breaker +29.3% / -20.6%; S&P +12.4% / -24.8%. 180 months.

**Calendar years:**

| Year | Strategy | Without breaker | S&P 500 | Months out (breaker) | Months at half | Entries |
|---|---:|---:|---:|---:|---:|---:|
| 2012 | +1.2% | +1.2% | +13.4% | 0 | 0 | 31 |
| 2013 | +54.3% | +54.3% | +29.6% | 0 | 0 | 30 |
| 2014 | +22.3% | +22.3% | +11.4% | 0 | 0 | 34 |
| 2015 | +9.1% | +9.1% | -0.7% | 0 | 0 | 24 |
| 2016 | +1.0% | +1.0% | +9.5% | 0 | 0 | 22 |
| 2017 | +61.0% | +61.0% | +19.4% | 0 | 0 | 27 |
| 2018 | +21.2% | +23.7% | -6.2% | 0 | 0 | 23 |
| 2019 | +47.6% | +46.7% | +28.9% | 0 | 1 | 28 |
| 2020 | +69.6% | +77.2% | +16.3% | 1 | 0 | 40 |
| 2021 | +34.9% | +34.9% | +26.9% | 0 | 0 | 28 |
| 2022 | -15.4% | -1.1% | -19.4% | 11 | 0 | 10 |
| 2023 | +28.7% | +44.9% | +24.2% | 2 | 0 | 52 |
| 2024 | +58.0% | +58.0% | +23.3% | 0 | 0 | 34 |
| 2025 | +13.3% | +20.2% | +16.4% | 0 | 0 | 39 |
| 2026 | +10.9% | +18.0% | +5.6% | 0 | 1 | 24 |

**Drawdowns deeper than 10% (strategy with breaker):**

| Peak (month before) | Trough | Depth | Recovered | Months under water |
|---|---|---:|---|---:|
| 2012-02 | 2012-09 | -16.6% | 2013-06 | 16 |
| 2014-01 | 2014-03 | -10.2% | 2014-05 | 4 |
| 2015-06 | 2016-01 | -19.5% | 2016-08 | 14 |
| 2018-08 | 2018-11 | -20.7% | 2019-02 | 6 |
| 2019-06 | 2019-08 | -13.4% | 2019-10 | 4 |
| 2019-12 | 2020-02 | -17.9% | 2020-04 | 4 |
| 2021-09 | 2023-01 | -19.0% | 2023-11 | 26 |
| 2024-12 | 2025-02 | -16.3% | 2025-05 | 5 |
| 2025-09 | 2026-02 | -15.3% | 2026-03 | 6 |
| 2026-05 | 2026-10 | -23.9% | not yet | 6 |

**Drawdowns deeper than 10% without the breaker (same picks):**

| Peak (month before) | Trough | Depth | Recovered | Months under water |
|---|---|---:|---|---:|
| 2012-02 | 2012-09 | -16.6% | 2013-06 | 16 |
| 2014-01 | 2014-03 | -10.2% | 2014-05 | 4 |
| 2015-06 | 2016-01 | -19.5% | 2016-08 | 14 |
| 2018-08 | 2018-11 | -19.0% | 2019-02 | 6 |
| 2019-06 | 2019-08 | -13.4% | 2019-10 | 4 |
| 2019-12 | 2020-02 | -14.4% | 2020-04 | 4 |
| 2021-09 | 2022-01 | -18.8% | 2022-10 | 13 |
| 2023-06 | 2023-09 | -13.7% | 2023-11 | 5 |
| 2024-12 | 2025-02 | -16.3% | 2025-05 | 5 |
| 2025-09 | 2026-02 | -15.3% | 2026-03 | 6 |
| 2026-05 | 2026-10 | -20.6% | not yet | 6 |

**Breaker periods (exposure below 100% at a month-end; the storm-warning strategy was in cash, short or at the 0.5× ladder step):**

| From (month-end) | To | Months | Exposure | S&P over the period | Picks unprotected would have done |
|---|---|---:|---|---:|---:|
| 2018-12 | 2018-12 | 1 | 50% | +7.9% | +12.8% |
| 2020-03 | 2020-03 | 1 | 0% | +12.7% | +14.6% |
| 2022-01 | 2023-01 | 13 | 0% | -12.1% | +24.3% |
| 2026-11 | open | 1 | 50% | -1.6% | +4.3% |

**Trades:** 446 round trips, win rate 51%, 44% beat the S&P over their holding period, average +19.1%, median +0.6%, 14% gained 50%+, 2% lost 30%+, average holding 6.9 months.


**Best 15 trades:**

| Ticker | Entry | Exit | Months | Return | S&P same period |
|---|---|---|---:|---:|---:|
| SE | 2019-12 | 2021-11 | 23 | +595.3% | +41.4% |
| VIPS | 2013-03 | 2014-12 | 21 | +543.4% | +31.2% |
| APP | 2024-02 | 2025-02 | 12 | +445.4% | +16.8% |
| XYZ | 2017-01 | 2018-11 | 22 | +377.7% | +21.1% |
| HTHT | 2015-09 | 2017-11 | 26 | +348.0% | +37.9% |
| TEAM | 2017-04 | 2019-10 | 30 | +241.0% | +27.4% |
| PLTR | 2024-06 | 2025-02 | 8 | +235.3% | +9.0% |
| ANET | 2016-08 | 2018-06 | 22 | +223.2% | +25.2% |
| AVGO | 2023-02 | 2025-03 | 25 | +192.9% | +41.4% |
| FIX | 2025-06 | 2026-08 | 14 | +189.0% | +23.9% |
| XPO | 2016-08 | 2018-07 | 23 | +178.5% | +29.7% |
| ZM | 2020-04 | 2020-12 | 8 | +149.6% | +29.0% |
| OKTA | 2018-02 | 2019-09 | 19 | +146.9% | +9.7% |
| NVDA | 2023-12 | 2025-01 | 13 | +142.5% | +26.6% |
| RBLX | 2024-08 | 2025-10 | 14 | +136.6% | +21.1% |

**Worst 15 trades:**

| Ticker | Entry | Exit | Months | Return | S&P same period |
|---|---|---|---:|---:|---:|
| MU | 2026-09 | 2026-11 | 2 | -39.4% | -4.0% |
| AXON | 2018-09 | 2018-11 | 2 | -36.5% | -5.3% |
| CVNA | 2019-08 | 2020-03 | 7 | -36.3% | -11.7% |
| ALAB | 2026-06 | 2026-07 | 1 | -35.6% | -0.1% |
| AFRM | 2024-11 | 2025-03 | 4 | -35.5% | -7.0% |
| ULTA | 2019-03 | 2019-08 | 5 | -31.8% | +3.2% |
| AMD | 2026-09 | 2026-11 | 2 | -30.2% | -4.0% |
| DDOG | 2023-07 | 2023-10 | 3 | -30.2% | -8.6% |
| RKLB | 2026-05 | 2026-06 | 1 | -29.2% | -1.1% |
| SOFI | 2024-11 | 2025-03 | 4 | -29.1% | -7.0% |
| FTNT | 2020-01 | 2020-04 | 3 | -28.6% | -9.7% |
| NOW | 2015-11 | 2016-01 | 2 | -28.5% | -6.7% |
| MELI | 2012-03 | 2012-05 | 2 | -28.2% | -7.0% |
| WDAY | 2016-09 | 2016-12 | 3 | -27.9% | +3.3% |
| TEAM | 2026-10 | 2026-11 | 1 | -27.1% | -3.1% |

**Where the return comes from (trade return buckets; contribution = sum of trade returns in the bucket, equal-weight basis):**

| Bucket | Trades | Share of trades | Sum of returns |
|---|---:|---:|---:|
| < −30% | 8 | 2% | -275.5% |
| −30…−10% | 115 | 26% | -1862.2% |
| −10…0% | 94 | 21% | -431.1% |
| 0…10% | 57 | 13% | +216.5% |
| 10…30% | 67 | 15% | +1238.4% |
| 30…50% | 44 | 10% | +1777.2% |
| 50…100% | 35 | 8% | +2437.8% |
| > 100% | 26 | 6% | +5420.2% |

**Names held most (months in the portfolio, all trades):**

| Ticker | Trades | Months held | Avg trade | Sum of trade returns |
|---|---:|---:|---:|---:|
| NOW | 11 | 86 | +14.8% | +162.9% |
| META | 10 | 85 | +13.4% | +133.9% |
| FTNT | 11 | 67 | +12.3% | +135.1% |
| BKNG | 10 | 63 | +7.1% | +70.6% |
| CRM | 11 | 60 | +2.3% | +25.6% |
| TEAM | 6 | 60 | +47.8% | +286.7% |
| GOOGL | 7 | 59 | +15.7% | +110.0% |
| AVGO | 4 | 59 | +69.4% | +277.7% |
| 0700.HK | 7 | 58 | +28.7% | +200.8% |
| ANET | 8 | 58 | +33.5% | +267.9% |
| NVDA | 5 | 56 | +54.9% | +274.6% |
| GOOG | 6 | 55 | +18.5% | +111.1% |
| AMZN | 6 | 53 | +21.2% | +127.1% |
| VRTX | 7 | 48 | +5.9% | +41.1% |
| PANW | 4 | 48 | +44.0% | +176.0% |
| ULTA | 6 | 48 | +1.2% | +7.3% |
| AXON | 10 | 47 | +8.6% | +86.3% |
| TDG | 3 | 46 | +39.7% | +119.0% |
| ADBE | 4 | 45 | +39.0% | +156.0% |
| VEEV | 8 | 44 | +12.5% | +100.1% |
| WDAY | 9 | 44 | -3.8% | -34.1% |
| MELI | 11 | 44 | -2.0% | -22.2% |
| OKTA | 6 | 43 | +23.8% | +142.9% |
| APO | 4 | 42 | +35.8% | +143.2% |
| CRWD | 6 | 41 | +27.7% | +166.2% |

**Open positions at the last month-end (2026-11-30), 8 names:** APH (since 2026-06, -17.1%), CRWD (since 2026-07, +30.6%), INCY (since 2026-06, +0.4%), INSM (since 2026-11, -0.1%), IOT (since 2026-10, -3.5%), LLY (since 2026-06, +11.8%), PLTR (since 2026-10, -5.8%), SNOW (since 2026-07, -4.2%)


**Most-held names by year:**

| Year | Names (most months first) |
|---|---|
| 2012 | AAPL, ULTA, VRSK, SWKS, CDNS, CRM, 0700.HK, AMZN |
| 2013 | GOOG, GOOGL, TDG, VRSK, URI, INCY, UTHR, 0700.HK |
| 2014 | TDG, MCO, VIPS, URI, META, PANW, TTWO, LRCX |
| 2015 | EXPE, META, ULTA, REGN, DXCM, CRM, PANW, FTNT |
| 2016 | HTHT, AVGO, META, ULTA, EW, VEEV, BKNG, 0700.HK |
| 2017 | AVGO, ANET, XPO, ADBE, WCN, MPWR, XYZ, HTHT |
| 2018 | TEAM, CNC, V, FTNT, OKTA, XYZ, EW, ADBE |
| 2019 | EW, TEAM, VEEV, OKTA, MDB, WDAY, ZS, NOW |
| 2020 | SE, NOW, OKTA, TEAM, ADBE, GOOG, GOOGL, 0700.HK |
| 2021 | GOOG, GOOGL, BX, FTNT, KKR, NVDA, SE, APO |
| 2022 | VRTX, REGN, AXON, KLAC, ANET, DHI, MCHP, PDD |
| 2023 | KLAC, CDNS, 3711.TW, AVGO, ANET, VRTX, ON, BKNG |
| 2024 | AVGO, APO, FIX, AER, ANET, BKNG, NVDA, RCL |
| 2025 | PLTR, DASH, AVGO, RBLX, ZS, FIX, SOFI, NET |
| 2026 | 2330.TW, INCY, LLY, FIX, NVDA, VRT, ANET, APH |

## Breakdown — weights 35/35/25/2/2/0 (35/35/25/2.5/2.5/0), event-driven + storm-warning breaker

CAGR +25.8%, max drawdown -26.0%, Sharpe 1.10, Calmar 0.99, 62% of months positive, 63% of months ahead of the S&P; without the breaker +29.8% / -22.7%; S&P +12.4% / -24.8%. 180 months.

**Calendar years:**

| Year | Strategy | Without breaker | S&P 500 | Months out (breaker) | Months at half | Entries |
|---|---:|---:|---:|---:|---:|---:|
| 2012 | +1.1% | +1.1% | +13.4% | 0 | 0 | 30 |
| 2013 | +55.4% | +55.4% | +29.6% | 0 | 0 | 26 |
| 2014 | +26.4% | +26.4% | +11.4% | 0 | 0 | 33 |
| 2015 | +7.2% | +7.2% | -0.7% | 0 | 0 | 24 |
| 2016 | +3.5% | +3.5% | +9.5% | 0 | 0 | 20 |
| 2017 | +66.1% | +66.1% | +19.4% | 0 | 0 | 24 |
| 2018 | +19.5% | +22.1% | -6.2% | 0 | 0 | 24 |
| 2019 | +48.0% | +47.3% | +28.9% | 0 | 1 | 29 |
| 2020 | +77.5% | +83.4% | +16.3% | 1 | 0 | 45 |
| 2021 | +30.4% | +30.4% | +26.9% | 0 | 0 | 28 |
| 2022 | -16.5% | -1.7% | -19.4% | 11 | 0 | 10 |
| 2023 | +28.5% | +44.7% | +24.2% | 2 | 0 | 52 |
| 2024 | +57.4% | +57.4% | +23.3% | 0 | 0 | 34 |
| 2025 | +13.6% | +20.5% | +16.4% | 0 | 0 | 40 |
| 2026 | +9.3% | +17.5% | +5.6% | 0 | 1 | 22 |

**Drawdowns deeper than 10% (strategy with breaker):**

| Peak (month before) | Trough | Depth | Recovered | Months under water |
|---|---|---:|---|---:|
| 2012-02 | 2012-06 | -17.0% | 2013-06 | 16 |
| 2015-06 | 2016-01 | -20.4% | 2016-08 | 14 |
| 2018-08 | 2018-11 | -21.4% | 2019-02 | 6 |
| 2019-06 | 2019-08 | -13.7% | 2019-10 | 4 |
| 2019-12 | 2020-02 | -19.1% | 2020-04 | 4 |
| 2021-09 | 2023-01 | -22.0% | 2023-11 | 26 |
| 2024-12 | 2025-02 | -16.3% | 2025-05 | 5 |
| 2025-09 | 2026-02 | -14.9% | 2026-03 | 6 |
| 2026-05 | 2026-10 | -26.0% | not yet | 6 |

**Drawdowns deeper than 10% without the breaker (same picks):**

| Peak (month before) | Trough | Depth | Recovered | Months under water |
|---|---|---:|---|---:|
| 2012-02 | 2012-06 | -17.0% | 2013-06 | 16 |
| 2015-06 | 2016-01 | -20.4% | 2016-08 | 14 |
| 2018-08 | 2018-11 | -19.6% | 2019-02 | 6 |
| 2019-06 | 2019-08 | -13.7% | 2019-10 | 4 |
| 2019-12 | 2020-02 | -16.2% | 2020-04 | 4 |
| 2021-09 | 2022-01 | -21.4% | 2022-10 | 13 |
| 2023-06 | 2023-09 | -14.5% | 2023-11 | 5 |
| 2024-12 | 2025-02 | -16.3% | 2025-05 | 5 |
| 2025-09 | 2026-02 | -14.9% | 2026-03 | 6 |
| 2026-05 | 2026-10 | -22.7% | not yet | 6 |

**Breaker periods (exposure below 100% at a month-end; the storm-warning strategy was in cash, short or at the 0.5× ladder step):**

| From (month-end) | To | Months | Exposure | S&P over the period | Picks unprotected would have done |
|---|---|---:|---|---:|---:|
| 2018-12 | 2018-12 | 1 | 50% | +7.9% | +13.0% |
| 2020-03 | 2020-03 | 1 | 0% | +12.7% | +16.2% |
| 2022-01 | 2023-01 | 13 | 0% | -12.1% | +23.2% |
| 2026-11 | open | 1 | 50% | -1.6% | +5.9% |

**Trades:** 441 round trips, win rate 51%, 43% beat the S&P over their holding period, average +19.8%, median +0.4%, 14% gained 50%+, 2% lost 30%+, average holding 6.8 months.


**Best 15 trades:**

| Ticker | Entry | Exit | Months | Return | S&P same period |
|---|---|---|---:|---:|---:|
| SE | 2019-12 | 2021-11 | 23 | +595.3% | +41.4% |
| VIPS | 2013-03 | 2014-12 | 21 | +543.4% | +31.2% |
| APP | 2024-02 | 2025-02 | 12 | +445.4% | +16.8% |
| XYZ | 2017-01 | 2018-11 | 22 | +377.7% | +21.1% |
| TSLA | 2020-04 | 2021-04 | 12 | +353.7% | +43.6% |
| HTHT | 2015-09 | 2017-11 | 26 | +348.0% | +37.9% |
| TEAM | 2017-04 | 2019-10 | 30 | +241.0% | +27.4% |
| PLTR | 2024-06 | 2025-02 | 8 | +235.3% | +9.0% |
| ANET | 2016-08 | 2018-06 | 22 | +223.2% | +25.2% |
| NFLX | 2016-11 | 2018-09 | 22 | +219.8% | +32.5% |
| AVGO | 2023-02 | 2025-03 | 25 | +192.9% | +41.4% |
| FIX | 2025-06 | 2026-08 | 14 | +189.0% | +23.9% |
| XPO | 2016-08 | 2018-07 | 23 | +178.5% | +29.7% |
| ZM | 2020-04 | 2020-12 | 8 | +149.6% | +29.0% |
| OKTA | 2018-02 | 2019-09 | 19 | +146.9% | +9.7% |

**Worst 15 trades:**

| Ticker | Entry | Exit | Months | Return | S&P same period |
|---|---|---|---:|---:|---:|
| MU | 2026-09 | 2026-11 | 2 | -39.4% | -4.0% |
| AXON | 2018-09 | 2018-11 | 2 | -36.5% | -5.3% |
| CVNA | 2019-08 | 2020-03 | 7 | -36.3% | -11.7% |
| ALAB | 2026-06 | 2026-07 | 1 | -35.6% | -0.1% |
| AFRM | 2024-11 | 2025-03 | 4 | -35.5% | -7.0% |
| ULTA | 2019-03 | 2019-08 | 5 | -31.8% | +3.2% |
| AMD | 2026-09 | 2026-11 | 2 | -30.2% | -4.0% |
| DDOG | 2023-07 | 2023-10 | 3 | -30.2% | -8.6% |
| RKLB | 2026-05 | 2026-06 | 1 | -29.2% | -1.1% |
| SOFI | 2024-11 | 2025-03 | 4 | -29.1% | -7.0% |
| FTNT | 2020-01 | 2020-04 | 3 | -28.6% | -9.7% |
| NOW | 2015-11 | 2016-01 | 2 | -28.5% | -6.7% |
| MELI | 2012-03 | 2012-05 | 2 | -28.2% | -7.0% |
| MDB | 2021-10 | 2022-01 | 3 | -28.0% | -2.0% |
| WDAY | 2016-09 | 2016-12 | 3 | -27.9% | +3.3% |

**Where the return comes from (trade return buckets; contribution = sum of trade returns in the bucket, equal-weight basis):**

| Bucket | Trades | Share of trades | Sum of returns |
|---|---:|---:|---:|
| < −30% | 8 | 2% | -275.5% |
| −30…−10% | 118 | 27% | -1921.8% |
| −10…0% | 92 | 21% | -419.7% |
| 0…10% | 56 | 13% | +205.5% |
| 10…30% | 65 | 15% | +1203.8% |
| 30…50% | 40 | 9% | +1623.3% |
| 50…100% | 36 | 8% | +2547.7% |
| > 100% | 26 | 6% | +5765.1% |

**Names held most (months in the portfolio, all trades):**

| Ticker | Trades | Months held | Avg trade | Sum of trade returns |
|---|---:|---:|---:|---:|
| NOW | 11 | 88 | +15.9% | +174.5% |
| META | 10 | 78 | +10.3% | +103.0% |
| FTNT | 11 | 67 | +12.3% | +135.1% |
| CRM | 11 | 60 | +2.3% | +25.6% |
| TEAM | 6 | 60 | +47.8% | +286.7% |
| AVGO | 4 | 59 | +69.4% | +277.7% |
| GOOGL | 7 | 59 | +15.7% | +110.0% |
| 0700.HK | 7 | 58 | +28.7% | +200.8% |
| ANET | 8 | 58 | +33.5% | +267.9% |
| GOOG | 6 | 55 | +18.5% | +111.1% |
| AMZN | 6 | 53 | +21.2% | +127.1% |
| WDAY | 10 | 51 | -3.2% | -31.6% |
| AXON | 10 | 50 | +11.4% | +114.4% |
| VRTX | 7 | 48 | +5.9% | +41.1% |
| PANW | 4 | 48 | +44.0% | +176.0% |
| TDG | 3 | 46 | +39.7% | +119.0% |
| INCY | 5 | 45 | +34.5% | +172.6% |
| ADBE | 4 | 45 | +39.0% | +156.0% |
| BKNG | 7 | 44 | +7.2% | +50.3% |
| MELI | 11 | 44 | -2.0% | -22.2% |
| VEEV | 8 | 44 | +12.5% | +100.1% |
| NVDA | 4 | 44 | +51.0% | +204.0% |
| OKTA | 6 | 43 | +23.8% | +142.9% |
| APO | 4 | 42 | +35.8% | +143.2% |
| HTHT | 4 | 42 | +91.5% | +366.1% |

**Open positions at the last month-end (2026-11-30), 7 names:** APH (since 2026-06, -17.1%), CRWD (since 2026-07, +30.6%), INSM (since 2026-11, -0.1%), IOT (since 2026-10, -3.5%), LLY (since 2026-06, +11.8%), PLTR (since 2026-10, -5.8%), SNOW (since 2026-07, -4.2%)


**Most-held names by year:**

| Year | Names (most months first) |
|---|---|
| 2012 | AAPL, ULTA, SWKS, CRM, 0700.HK, AMZN, CDNS, GOOG |
| 2013 | GOOG, GOOGL, TDG, VRSK, URI, INCY, UTHR, 0700.HK |
| 2014 | TDG, MCO, VIPS, URI, META, 8035.T, PANW, TTWO |
| 2015 | EXPE, META, REGN, INCY, DXCM, CRM, PANW, FTNT |
| 2016 | HTHT, AVGO, META, ULTA, MPWR, VEEV, 0700.HK, TDG |
| 2017 | AVGO, MPWR, ANET, XPO, ADBE, NFLX, WCN, XYZ |
| 2018 | TEAM, CNC, V, FTNT, OKTA, XYZ, ADBE, WCN |
| 2019 | TEAM, VEEV, OKTA, MDB, WDAY, ZS, NOW, HEI |
| 2020 | SE, NOW, OKTA, TEAM, ADBE, GOOG, GOOGL, 0700.HK |
| 2021 | GOOG, GOOGL, BX, FTNT, KKR, SE, APO, NOW |
| 2022 | VRTX, REGN, AXON, KLAC, ANET, DHI, MCHP, PDD |
| 2023 | KLAC, CDNS, 3711.TW, AVGO, ANET, VRTX, ON, BKNG |
| 2024 | AVGO, APO, AER, ANET, BKNG, NVDA, RCL, APP |
| 2025 | PLTR, DASH, AVGO, RBLX, ZS, FIX, SOFI, NET |
| 2026 | 2330.TW, LLY, FIX, NVDA, VRT, ANET, APH, MU |

## Breakdown — weights 22/35/24/6/7/6 (22/35/24/6/7/6), event-driven + storm-warning breaker

CAGR +24.0%, max drawdown -21.4%, Sharpe 1.12, Calmar 1.12, 62% of months positive, 62% of months ahead of the S&P; without the breaker +25.2% / -28.6%; S&P +12.4% / -24.8%. 180 months.

**Calendar years:**

| Year | Strategy | Without breaker | S&P 500 | Months out (breaker) | Months at half | Entries |
|---|---:|---:|---:|---:|---:|---:|
| 2012 | +4.0% | +4.0% | +13.4% | 0 | 0 | 33 |
| 2013 | +54.7% | +54.7% | +29.6% | 0 | 0 | 29 |
| 2014 | +27.5% | +27.5% | +11.4% | 0 | 0 | 35 |
| 2015 | +5.8% | +5.8% | -0.7% | 0 | 0 | 26 |
| 2016 | +2.4% | +2.4% | +9.5% | 0 | 0 | 21 |
| 2017 | +59.6% | +59.6% | +19.4% | 0 | 0 | 23 |
| 2018 | +15.0% | +17.4% | -6.2% | 0 | 0 | 27 |
| 2019 | +43.8% | +43.2% | +28.9% | 0 | 1 | 32 |
| 2020 | +70.9% | +76.2% | +16.3% | 1 | 0 | 37 |
| 2021 | +29.2% | +29.2% | +26.9% | 0 | 0 | 24 |
| 2022 | -14.7% | -26.4% | -19.4% | 11 | 0 | 11 |
| 2023 | +23.1% | +38.8% | +24.2% | 2 | 0 | 58 |
| 2024 | +46.4% | +46.4% | +23.3% | 0 | 0 | 33 |
| 2025 | +8.8% | +15.4% | +16.4% | 0 | 0 | 38 |
| 2026 | +16.9% | +24.3% | +5.6% | 0 | 1 | 23 |

**Drawdowns deeper than 10% (strategy with breaker):**

| Peak (month before) | Trough | Depth | Recovered | Months under water |
|---|---|---:|---|---:|
| 2012-02 | 2012-09 | -15.6% | 2013-06 | 16 |
| 2015-06 | 2016-01 | -19.7% | 2016-08 | 14 |
| 2018-08 | 2018-11 | -20.6% | 2019-02 | 6 |
| 2019-06 | 2019-08 | -10.7% | 2019-11 | 5 |
| 2019-12 | 2020-02 | -16.9% | 2020-04 | 4 |
| 2021-09 | 2023-01 | -18.8% | 2023-11 | 26 |
| 2024-12 | 2025-02 | -15.0% | 2025-05 | 5 |
| 2025-09 | 2025-11 | -13.1% | 2026-03 | 6 |
| 2026-05 | 2026-10 | -21.4% | not yet | 6 |

**Drawdowns deeper than 10% without the breaker (same picks):**

| Peak (month before) | Trough | Depth | Recovered | Months under water |
|---|---|---:|---|---:|
| 2012-02 | 2012-09 | -15.6% | 2013-06 | 16 |
| 2015-06 | 2016-01 | -19.7% | 2016-08 | 14 |
| 2018-08 | 2018-11 | -18.9% | 2019-02 | 6 |
| 2019-06 | 2019-08 | -10.7% | 2019-11 | 5 |
| 2019-12 | 2020-02 | -14.4% | 2020-04 | 4 |
| 2021-09 | 2022-11 | -28.6% | 2023-12 | 27 |
| 2024-12 | 2025-02 | -15.0% | 2025-04 | 4 |
| 2025-09 | 2025-11 | -13.1% | 2026-03 | 6 |
| 2026-05 | 2026-10 | -18.3% | not yet | 6 |

**Breaker periods (exposure below 100% at a month-end; the storm-warning strategy was in cash, short or at the 0.5× ladder step):**

| From (month-end) | To | Months | Exposure | S&P over the period | Picks unprotected would have done |
|---|---|---:|---|---:|---:|
| 2018-12 | 2018-12 | 1 | 50% | +7.9% | +16.2% |
| 2020-03 | 2020-03 | 1 | 0% | +12.7% | +13.9% |
| 2022-01 | 2023-01 | 13 | 0% | -12.1% | -8.5% |
| 2026-11 | open | 1 | 50% | -1.6% | +4.8% |

**Trades:** 450 round trips, win rate 48%, 43% beat the S&P over their holding period, average +17.1%, median -0.7%, 13% gained 50%+, 1% lost 30%+, average holding 6.7 months.


**Best 15 trades:**

| Ticker | Entry | Exit | Months | Return | S&P same period |
|---|---|---|---:|---:|---:|
| SE | 2019-12 | 2021-11 | 23 | +595.3% | +41.4% |
| VIPS | 2013-03 | 2014-12 | 21 | +543.4% | +31.2% |
| APP | 2024-02 | 2025-02 | 12 | +445.4% | +16.8% |
| HTHT | 2015-09 | 2017-11 | 26 | +348.0% | +37.9% |
| TEAM | 2017-04 | 2019-10 | 30 | +241.0% | +27.4% |
| PLTR | 2024-06 | 2025-02 | 8 | +235.3% | +9.0% |
| ANET | 2016-08 | 2018-06 | 22 | +223.2% | +25.2% |
| NFLX | 2016-11 | 2018-09 | 22 | +219.8% | +32.5% |
| FIX | 2025-06 | 2026-08 | 14 | +189.0% | +23.9% |
| XPO | 2016-08 | 2018-07 | 23 | +178.5% | +29.7% |
| ZM | 2020-04 | 2020-12 | 8 | +149.6% | +29.0% |
| ADBE | 2016-05 | 2018-10 | 29 | +147.1% | +29.3% |
| OKTA | 2018-02 | 2019-09 | 19 | +146.9% | +9.7% |
| NVDA | 2023-12 | 2025-01 | 13 | +142.5% | +26.6% |
| RBLX | 2024-08 | 2025-10 | 14 | +136.6% | +21.1% |

**Worst 15 trades:**

| Ticker | Entry | Exit | Months | Return | S&P same period |
|---|---|---|---:|---:|---:|
| MU | 2026-09 | 2026-11 | 2 | -39.4% | -4.0% |
| AXON | 2018-09 | 2018-11 | 2 | -36.5% | -5.3% |
| ALAB | 2026-06 | 2026-07 | 1 | -35.6% | -0.1% |
| AFRM | 2024-11 | 2025-03 | 4 | -35.5% | -7.0% |
| AMD | 2026-09 | 2026-11 | 2 | -30.2% | -4.0% |
| DDOG | 2023-07 | 2023-10 | 3 | -30.2% | -8.6% |
| RKLB | 2026-05 | 2026-06 | 1 | -29.2% | -1.1% |
| SOFI | 2024-11 | 2025-03 | 4 | -29.1% | -7.0% |
| FTNT | 2020-01 | 2020-04 | 3 | -28.6% | -9.7% |
| NOW | 2015-11 | 2016-01 | 2 | -28.5% | -6.7% |
| MELI | 2012-03 | 2012-05 | 2 | -28.2% | -7.0% |
| WDAY | 2016-09 | 2016-12 | 3 | -27.9% | +3.3% |
| TEAM | 2026-10 | 2026-11 | 1 | -27.1% | -3.1% |
| TSLA | 2023-07 | 2023-10 | 3 | -24.9% | -8.6% |
| ADSK | 2020-01 | 2020-03 | 2 | -24.9% | -19.9% |

**Where the return comes from (trade return buckets; contribution = sum of trade returns in the bucket, equal-weight basis):**

| Bucket | Trades | Share of trades | Sum of returns |
|---|---:|---:|---:|
| < −30% | 6 | 1% | -207.3% |
| −30…−10% | 122 | 27% | -1965.2% |
| −10…0% | 108 | 24% | -513.0% |
| 0…10% | 49 | 11% | +203.7% |
| 10…30% | 67 | 15% | +1254.3% |
| 30…50% | 41 | 9% | +1644.8% |
| 50…100% | 33 | 7% | +2292.2% |
| > 100% | 24 | 5% | +4978.4% |

**Names held most (months in the portfolio, all trades):**

| Ticker | Trades | Months held | Avg trade | Sum of trade returns |
|---|---:|---:|---:|---:|
| META | 10 | 85 | +13.4% | +133.9% |
| NOW | 10 | 68 | +13.3% | +132.5% |
| FTNT | 11 | 67 | +12.3% | +135.1% |
| GOOG | 8 | 64 | +14.0% | +112.1% |
| BKNG | 10 | 63 | +7.1% | +70.6% |
| TEAM | 6 | 60 | +47.8% | +286.7% |
| ANET | 9 | 59 | +28.2% | +253.9% |
| GOOGL | 7 | 59 | +15.7% | +110.0% |
| 0700.HK | 7 | 58 | +28.7% | +200.8% |
| CRM | 10 | 53 | +2.6% | +25.5% |
| AMZN | 6 | 53 | +21.2% | +127.1% |
| ULTA | 6 | 50 | +3.4% | +20.6% |
| ADBE | 4 | 49 | +44.2% | +176.6% |
| PANW | 4 | 48 | +44.0% | +176.0% |
| VRTX | 7 | 48 | +5.9% | +41.1% |
| TDG | 3 | 46 | +39.7% | +119.0% |
| VEEV | 9 | 46 | +9.6% | +86.7% |
| KLAC | 5 | 46 | +26.7% | +133.3% |
| AXON | 10 | 45 | +8.6% | +86.3% |
| MELI | 11 | 44 | -2.0% | -22.2% |
| WDAY | 9 | 44 | -3.8% | -34.1% |
| OKTA | 6 | 43 | +23.8% | +142.9% |
| APO | 4 | 42 | +35.8% | +143.2% |
| CRWD | 6 | 41 | +27.7% | +166.2% |
| HTHT | 4 | 40 | +91.1% | +364.6% |

**Open positions at the last month-end (2026-11-30), 8 names:** APH (since 2026-06, -17.1%), CRWD (since 2026-07, +30.6%), INCY (since 2026-06, +0.4%), IOT (since 2026-10, -3.5%), LLY (since 2026-06, +11.8%), PLTR (since 2026-10, -5.8%), SNOW (since 2026-07, -4.2%), VEEV (since 2026-10, -13.4%)


**Most-held names by year:**

| Year | Names (most months first) |
|---|---|
| 2012 | AAPL, ULTA, VRSK, SWKS, CDNS, JBHT, CRM, 0700.HK |
| 2013 | GOOG, GOOGL, TDG, WAB, VRSK, URI, CMCSA, INCY |
| 2014 | TDG, WAB, CMCSA, MCO, FFIV, VIPS, URI, META |
| 2015 | EXPE, META, ULTA, REGN, DXCM, PANW, FTNT, TDG |
| 2016 | HTHT, AVGO, META, ULTA, EW, ADBE, VEEV, BKNG |
| 2017 | AVGO, ADBE, ANET, XPO, NFLX, MPWR, HTHT, AMZN |
| 2018 | TEAM, CNC, V, FTNT, OKTA, XYZ, EW, ADBE |
| 2019 | EW, MA, TEAM, VEEV, OKTA, MDB, WDAY, ULTA |
| 2020 | SE, NOW, OKTA, TEAM, ADBE, GOOG, GOOGL, 0700.HK |
| 2021 | GOOG, GOOGL, BX, FTNT, SE, KLAC, APO, NOW |
| 2022 | VRTX, AAPL, REGN, CDNS, KLAC, ANET, DHI, MCHP |
| 2023 | KLAC, CDNS, 3711.TW, ANET, VRTX, LRCX, NVR, ON |
| 2024 | APO, FIX, AER, ANET, AXP, BKNG, NVDA, RCL |
| 2025 | PLTR, DASH, RBLX, ZS, FIX, SOFI, NET, SNOW |
| 2026 | 2330.TW, INCY, LLY, FIX, NVDA, EME, VRT, ANET |