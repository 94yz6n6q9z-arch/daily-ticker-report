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