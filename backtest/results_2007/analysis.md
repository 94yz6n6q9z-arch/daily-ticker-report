# Panel analysis — actions, weights, exclusions, circuit breaker

Panel: 1796 tickers × 229 month-ends (2007-12-31 → 2026-12-31); 73962 scored month-rows. Same caveats as summary.md: today's universe (survivorship), no costs, US fundamentals only, monthly granularity.


## A. Actions — what each entry trigger delivered

Event study: a 'new' state = the name was not in a buy state at the previous month-end. Forward returns are 12-month buy-and-hold from the month-end, excess over the S&P 500; no exit rule applied here (see the event-driven portfolios below for that).


**Score top decile**

| Entry / state | n | 12M excess mean | 12M excess median | 12M beat S&P | P(+50%) | P(+100%) | P(-30%) | 3M excess mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Breakout (new) | 145 | +12.9% | +6.3% | 57% | 24% | 6% | 8% | -0.7% |
| Pullback-buy (new) | 4 | +9.7% | +13.9% | 75% | 0% | 0% | 0% | -3.5% |
| Ignition (new) | 0 |  |  |  |  |  |  |  |
| Confirmed trend (entry from non-buy) | 480 | +13.4% | +6.4% | 57% | 23% | 5% | 6% | +2.8% |
| Any new buy state | 629 | +13.3% | +6.5% | 57% | 23% | 5% | 7% | +1.9% |
| Confirmed trend (persisting) | 1952 | +16.0% | +8.8% | 60% | 23% | 7% | 8% | +3.8% |
| Breakout (any, incl. persisting) | 336 | +11.1% | +3.9% | 54% | 20% | 5% | 8% | +0.6% |
| Any buy state (any month) | 2796 | +15.0% | +7.7% | 59% | 22% | 6% | 8% | +3.3% |
| Base | 1184 | +12.4% | +7.3% | 60% | 20% | 4% | 6% | +2.8% |
| Caution | 1008 | +15.3% | +9.4% | 60% | 24% | 6% | 6% | +3.3% |
| Exit | 1690 | +16.4% | +7.8% | 60% | 26% | 8% | 9% | +4.5% |

**Score top quintile**

| Entry / state | n | 12M excess mean | 12M excess median | 12M beat S&P | P(+50%) | P(+100%) | P(-30%) | 3M excess mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Breakout (new) | 305 | +10.1% | +3.8% | 56% | 19% | 5% | 7% | -0.2% |
| Pullback-buy (new) | 8 | +10.4% | +11.7% | 75% | 0% | 0% | 0% | -2.0% |
| Ignition (new) | 2 | -24.8% | -24.8% | 50% | 0% | 0% | 50% | +3.6% |
| Confirmed trend (entry from non-buy) | 978 | +11.2% | +5.7% | 58% | 19% | 4% | 6% | +1.9% |
| Any new buy state | 1293 | +10.9% | +5.3% | 57% | 19% | 4% | 6% | +1.4% |
| Confirmed trend (persisting) | 3706 | +13.2% | +6.1% | 58% | 20% | 5% | 6% | +3.0% |
| Breakout (any, incl. persisting) | 670 | +9.9% | +3.8% | 54% | 18% | 5% | 7% | +0.7% |
| Any buy state (any month) | 5409 | +12.3% | +5.8% | 58% | 20% | 5% | 7% | +2.5% |
| Base | 2607 | +10.0% | +5.6% | 59% | 17% | 3% | 5% | +2.2% |
| Caution | 2089 | +11.6% | +6.8% | 59% | 20% | 4% | 6% | +2.3% |
| Exit | 3430 | +15.1% | +7.5% | 61% | 24% | 7% | 8% | +3.9% |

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
| Base | 16875 | +6.0% | +3.2% | 56% | 10% | 2% | 3% | +1.5% |
| Caution | 11268 | +7.3% | +3.2% | 56% | 14% | 3% | 5% | +1.7% |
| Exit | 20517 | +12.4% | +6.1% | 59% | 20% | 6% | 7% | +3.2% |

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
| Score top decile | Any new buy state | Caution or Exit (current) | +19.8% | -39.2% | 1.00 | 0.51 | 62% | 62% | 16.22 | 519 | 49% | 44% | +16.8% | -0.5% | 13% | 2% | 6.85 |
| Score top decile | Any new buy state | Caution or Exit (current) + NDX storm regime | +21.5% | -23.7% | 1.15 | 0.91 | 58% | 62% | 16.22 | 519 | 47% | 45% | +16.7% | +0.0% | 13% | 2% | 6.85 |
| Score top decile | Any new buy state | Exit only | +16.9% | -42.9% | 0.88 | 0.39 | 62% | 61% | 21.18 | 428 | 52% | 43% | +24.2% | +2.1% | 18% | 4% | 10.84 |
| Score top decile | Any new buy state | TCB L2 (de-risk) | +18.6% | -35.9% | 0.99 | 0.52 | 61% | 61% | 21.11 | 466 | 54% | 49% | +20.5% | +5.3% | 18% | 2% | 9.88 |
| Score top decile | Any new buy state | TCB L3 (sell) | +19.6% | -37.0% | 1.02 | 0.53 | 63% | 64% | 21.92 | 457 | 54% | 49% | +24.2% | +4.9% | 19% | 4% | 10.46 |
| Score top decile | Any new buy state | TCB L3 (sell) + NDX storm regime | +21.9% | -20.0% | 1.23 | 1.09 | 58% | 64% | 21.92 | 457 | 53% | 50% | +24.3% | +4.5% | 18% | 3% | 10.46 |
| Score top decile | Any new buy state | Caution/Exit or TCB L2 | +20.5% | -30.8% | 1.03 | 0.67 | 61% | 61% | 15.10 | 545 | 48% | 45% | +13.9% | -0.7% | 12% | 1% | 6.04 |
| Score top decile | Any new buy state | Caution/Exit or TCB L2 + NDX storm regime | +22.2% | -24.7% | 1.18 | 0.90 | 57% | 61% | 15.10 | 545 | 47% | 46% | +13.9% | +0.0% | 12% | 1% | 6.04 |
| Score top decile | Any new buy state | Caution/Exit or score leaves top quintile | +19.9% | -36.0% | 0.98 | 0.55 | 62% | 61% | 13.91 | 523 | 49% | 45% | +14.2% | -0.5% | 10% | 2% | 5.83 |
| Score top decile | Any new buy state | Score leaves top quintile only (no tape exit) | +20.4% | -52.8% | 0.96 | 0.39 | 62% | 64% | 26.24 | 304 | 66% | 53% | +76.8% | +12.7% | 25% | 6% | 19.42 |
| Score top decile | Breakout (new) | Caution or Exit (current) | +19.5% | -27.1% | 0.96 | 0.72 | 58% | 59% | 5.01 | 147 | 48% | 46% | +17.5% | -0.7% | 12% | 1% | 7.16 |
| Score top decile | Breakout (new) | Caution or Exit (current) + NDX storm regime | +18.7% | -30.6% | 0.93 | 0.61 | 55% | 57% | 5.01 | 147 | 46% | 45% | +17.1% | -0.7% | 12% | 1% | 7.16 |
| Score top decile | Breakout (new) | Exit only | +12.0% | -46.8% | 0.66 | 0.26 | 56% | 57% | 7.11 | 140 | 52% | 42% | +20.2% | +2.1% | 20% | 4% | 10.77 |
| Score top decile | Breakout (new) | TCB L2 (de-risk) | +15.7% | -28.4% | 0.87 | 0.55 | 55% | 56% | 7.16 | 142 | 49% | 45% | +22.3% | -1.2% | 18% | 2% | 10.54 |
| Score top decile | Breakout (new) | Caution/Exit or TCB L2 | +15.8% | -40.0% | 0.80 | 0.39 | 54% | 55% | 4.52 | 148 | 44% | 43% | +14.6% | -1.5% | 11% | 1% | 6.23 |
| Score top decile | Breakout (new) | Caution/Exit or TCB L2 + NDX storm regime | +14.7% | -40.0% | 0.76 | 0.37 | 52% | 54% | 4.52 | 148 | 43% | 43% | +14.3% | -1.4% | 10% | 1% | 6.23 |
| Score top decile | Pullback-buy (new) | Caution or Exit (current) | +0.4% | -36.4% | 0.09 | 0.01 | 3% | 37% | 1.07 | 4 | 25% | 25% | +1.5% | -12.2% | 0% | 0% | 4.00 |
| Score top decile | Pullback-buy (new) | Caution or Exit (current) + NDX storm regime | +0.1% | -36.4% | 0.05 | 0.00 | 3% | 37% | 1.07 | 4 | 25% | 25% | -0.9% | -12.2% | 0% | 0% | 4.00 |
| Score top decile | Pullback-buy (new) | Exit only | -1.1% | -36.4% | -0.04 | -0.03 | 4% | 37% | 1.06 | 4 | 25% | 0% | -7.7% | -12.2% | 0% | 0% | 4.75 |
| Score top decile | Pullback-buy (new) | TCB L2 (de-risk) | -1.6% | -42.8% | -0.20 | -0.04 | 2% | 35% | 1.09 | 4 | 25% | 25% | -9.7% | -14.5% | 0% | 0% | 3.00 |
| Score top decile | Pullback-buy (new) | Caution/Exit or TCB L2 | -1.0% | -36.4% | -0.13 | -0.03 | 2% | 36% | 1.10 | 4 | 25% | 25% | -7.6% | -12.2% | 0% | 0% | 2.75 |
| Score top decile | Pullback-buy (new) | Caution/Exit or TCB L2 + NDX storm regime | -1.4% | -36.4% | -0.21 | -0.04 | 2% | 36% | 1.10 | 4 | 25% | 25% | -9.3% | -12.2% | 0% | 0% | 2.75 |
| Score top decile | Breakout or Pullback-buy (new) | Caution or Exit (current) | +20.1% | -27.1% | 0.98 | 0.74 | 58% | 59% | 5.09 | 151 | 48% | 45% | +17.1% | -1.0% | 12% | 1% | 7.08 |
| Score top decile | Breakout or Pullback-buy (new) | Caution or Exit (current) + NDX storm regime | +19.2% | -30.6% | 0.95 | 0.63 | 55% | 58% | 5.09 | 151 | 46% | 44% | +16.7% | -1.0% | 12% | 1% | 7.08 |
| Score top decile | Breakout or Pullback-buy (new) | Exit only | +12.1% | -47.2% | 0.66 | 0.26 | 56% | 57% | 7.20 | 144 | 51% | 41% | +19.4% | +1.0% | 19% | 3% | 10.60 |
| Score top decile | Breakout or Pullback-buy (new) | TCB L2 (de-risk) | +15.6% | -28.4% | 0.87 | 0.55 | 55% | 56% | 7.22 | 146 | 48% | 45% | +21.5% | -1.4% | 17% | 2% | 10.33 |
| Score top decile | Breakout or Pullback-buy (new) | TCB L3 (sell) | +15.6% | -28.4% | 0.87 | 0.55 | 55% | 57% | 7.67 | 145 | 49% | 45% | +23.4% | -1.0% | 19% | 4% | 11.06 |
| Score top decile | Breakout or Pullback-buy (new) | TCB L3 (sell) + NDX storm regime | +15.1% | -23.9% | 0.87 | 0.63 | 53% | 57% | 7.67 | 145 | 48% | 46% | +23.1% | -1.0% | 18% | 3% | 11.06 |
| Score top decile | Breakout or Pullback-buy (new) | Caution/Exit or TCB L2 | +15.9% | -40.0% | 0.80 | 0.40 | 54% | 56% | 4.57 | 152 | 43% | 43% | +14.0% | -1.7% | 11% | 1% | 6.14 |
| Score top decile | Breakout or Pullback-buy (new) | Caution/Exit or TCB L2 + NDX storm regime | +14.7% | -40.0% | 0.76 | 0.37 | 52% | 55% | 4.57 | 152 | 42% | 42% | +13.7% | -1.5% | 10% | 1% | 6.14 |
| Score top decile | Breakout or Pullback-buy (new) | Caution/Exit or score leaves top quintile | +21.9% | -27.1% | 1.00 | 0.81 | 58% | 60% | 4.33 | 151 | 48% | 44% | +16.6% | -1.0% | 9% | 1% | 6.02 |
| Score top decile | Breakout or Pullback-buy (new) | Score leaves top quintile only (no tape exit) | +20.0% | -37.7% | 1.01 | 0.53 | 61% | 57% | 11.65 | 118 | 64% | 48% | +86.0% | +11.8% | 26% | 7% | 20.93 |
| Score top decile | Confirmed trend (entry from non-buy) | Caution or Exit (current) | +22.6% | -36.7% | 1.09 | 0.62 | 63% | 60% | 12.86 | 413 | 50% | 45% | +17.4% | -0.1% | 14% | 2% | 6.76 |
| Score top decile | Confirmed trend (entry from non-buy) | Caution or Exit (current) + NDX storm regime | +24.1% | -21.6% | 1.24 | 1.11 | 59% | 60% | 12.86 | 413 | 49% | 46% | +17.4% | +0.0% | 13% | 2% | 6.76 |
| Score top decile | Confirmed trend (entry from non-buy) | Exit only | +18.9% | -40.5% | 0.95 | 0.47 | 61% | 62% | 17.58 | 350 | 52% | 44% | +25.4% | +1.5% | 18% | 4% | 10.90 |
| Score top decile | Confirmed trend (entry from non-buy) | TCB L2 (de-risk) | +19.1% | -35.9% | 0.99 | 0.53 | 64% | 61% | 17.75 | 379 | 55% | 51% | +21.0% | +6.0% | 20% | 2% | 10.16 |
| Score top decile | Confirmed trend (entry from non-buy) | Caution/Exit or TCB L2 | +22.3% | -30.8% | 1.10 | 0.72 | 60% | 60% | 11.92 | 429 | 50% | 46% | +14.2% | -0.1% | 13% | 1% | 6.00 |
| Score top decile | Confirmed trend (entry from non-buy) | Caution/Exit or TCB L2 + NDX storm regime | +23.6% | -22.8% | 1.23 | 1.04 | 57% | 61% | 11.92 | 429 | 48% | 47% | +14.3% | +0.0% | 12% | 1% | 6.00 |
| Score top decile | Any buy state (enter whenever in one) | Caution or Exit (current) | +21.1% | -40.9% | 1.05 | 0.52 | 63% | 63% | 20.96 | 670 | 50% | 45% | +17.8% | +0.1% | 13% | 2% | 6.94 |
| Score top decile | Any buy state (enter whenever in one) | Caution or Exit (current) + NDX storm regime | +23.2% | -24.9% | 1.21 | 0.93 | 58% | 63% | 20.96 | 670 | 49% | 47% | +17.9% | +0.0% | 13% | 1% | 6.94 |
| Score top decile | Any buy state (enter whenever in one) | Exit only | +17.9% | -44.0% | 0.92 | 0.41 | 64% | 61% | 27.44 | 545 | 53% | 45% | +25.7% | +3.1% | 19% | 3% | 11.18 |
| Score top decile | Any buy state (enter whenever in one) | TCB L2 (de-risk) | +18.7% | -40.5% | 0.98 | 0.46 | 64% | 61% | 27.95 | 648 | 54% | 49% | +20.8% | +4.1% | 18% | 2% | 9.53 |
| Score top decile | Any buy state (enter whenever in one) | Caution/Exit or TCB L2 | +20.3% | -38.6% | 1.03 | 0.53 | 63% | 62% | 20.33 | 759 | 49% | 45% | +14.4% | -0.5% | 12% | 1% | 5.92 |
| Score top decile | Any buy state (enter whenever in one) | Caution/Exit or TCB L2 + NDX storm regime | +23.1% | -21.8% | 1.24 | 1.06 | 58% | 63% | 20.33 | 759 | 48% | 47% | +14.5% | +0.0% | 11% | 1% | 5.92 |
| Score top quintile | Any new buy state | Caution or Exit (current) | +17.4% | -39.2% | 0.95 | 0.44 | 63% | 62% | 30.95 | 1022 | 48% | 42% | +14.7% | -0.7% | 11% | 1% | 6.66 |
| Score top quintile | Any new buy state | Caution or Exit (current) + NDX storm regime | +19.8% | -20.5% | 1.15 | 0.97 | 59% | 62% | 30.95 | 1022 | 48% | 43% | +14.5% | +0.0% | 11% | 1% | 6.66 |
| Score top quintile | Any new buy state | Caution/Exit or TCB L2 | +15.7% | -36.7% | 0.90 | 0.43 | 61% | 60% | 28.70 | 1072 | 48% | 43% | +11.2% | -0.7% | 9% | 1% | 5.89 |
| Score top quintile | Any new buy state | Caution/Exit or TCB L2 + NDX storm regime | +18.6% | -21.3% | 1.13 | 0.87 | 57% | 60% | 28.70 | 1072 | 47% | 43% | +11.2% | +0.0% | 9% | 0% | 5.89 |
| Score top quintile | Breakout or Pullback-buy (new) | Caution or Exit (current) | +19.3% | -26.5% | 1.03 | 0.73 | 57% | 62% | 10.35 | 309 | 53% | 45% | +15.8% | +1.1% | 11% | 1% | 7.27 |
| Score top quintile | Breakout or Pullback-buy (new) | Caution or Exit (current) + NDX storm regime | +19.4% | -21.4% | 1.07 | 0.91 | 54% | 62% | 10.35 | 309 | 52% | 45% | +15.1% | +0.7% | 11% | 1% | 7.27 |
| Score top quintile | Breakout or Pullback-buy (new) | Caution/Exit or TCB L2 | +17.3% | -27.7% | 0.93 | 0.62 | 57% | 59% | 9.17 | 310 | 51% | 43% | +12.7% | +0.7% | 9% | 0% | 6.36 |
| Score top quintile | Breakout or Pullback-buy (new) | Caution/Exit or TCB L2 + NDX storm regime | +16.7% | -25.8% | 0.94 | 0.65 | 52% | 58% | 9.17 | 310 | 50% | 43% | +12.2% | +0.0% | 9% | 0% | 6.36 |
| Inflection list | Any new buy state | Caution or Exit (current) | +17.4% | -46.6% | 0.98 | 0.37 | 64% | 67% | 66.09 | 2170 | 51% | 42% | +13.5% | +0.7% | 10% | 1% | 6.82 |
| Inflection list | Any new buy state | Caution or Exit (current) + NDX storm regime | +19.8% | -19.7% | 1.22 | 1.00 | 58% | 66% | 66.09 | 2170 | 51% | 44% | +13.5% | +0.5% | 9% | 1% | 6.82 |
| Inflection list | Any new buy state | Caution/Exit or TCB L2 | +17.3% | -30.9% | 1.05 | 0.56 | 63% | 64% | 62.32 | 2239 | 51% | 42% | +11.6% | +0.5% | 8% | 1% | 6.18 |
| Inflection list | Any new buy state | Caution/Exit or TCB L2 + NDX storm regime | +18.0% | -19.3% | 1.18 | 0.93 | 57% | 64% | 62.32 | 2239 | 50% | 44% | +11.6% | +0.3% | 8% | 1% | 6.18 |
| Inflection list | Breakout or Pullback-buy (new) | Caution or Exit (current) | +19.2% | -27.8% | 1.06 | 0.69 | 63% | 64% | 20.16 | 599 | 55% | 45% | +14.9% | +2.9% | 11% | 1% | 7.44 |
| Inflection list | Breakout or Pullback-buy (new) | Caution or Exit (current) + NDX storm regime | +19.9% | -24.0% | 1.16 | 0.83 | 57% | 62% | 20.16 | 599 | 55% | 45% | +14.6% | +2.3% | 11% | 1% | 7.44 |
| Inflection list | Breakout or Pullback-buy (new) | Caution/Exit or TCB L2 | +17.2% | -26.4% | 1.02 | 0.65 | 61% | 60% | 18.47 | 603 | 54% | 45% | +12.1% | +2.0% | 9% | 1% | 6.68 |
| Inflection list | Breakout or Pullback-buy (new) | Caution/Exit or TCB L2 + NDX storm regime | +16.8% | -26.4% | 1.04 | 0.64 | 54% | 58% | 18.47 | 603 | 53% | 45% | +11.9% | +1.7% | 9% | 1% | 6.68 |
| Score top decile | Monthly filter: top decile ∩ buy state (reference) | monthly re-selection | +21.1% | -42.4% | 1.00 | 0.50 | 63% | 59% | 13.16 |  |  |  |  |  |  |  |  |
| Score top decile | Monthly filter: top decile ∩ buy state (reference) | monthly re-selection + NDX storm regime | +23.7% | -24.8% | 1.18 | 0.96 | 58% | 61% | 13.16 |  |  |  |  |  |  |  |  |
| Score top decile | Monthly filter: top decile, any state (reference) | monthly re-selection | +22.6% | -45.2% | 1.07 | 0.50 | 65% | 62% | 31.12 |  |  |  |  |  |  |  |  |
| Score top decile | Monthly filter: top decile, any state (reference) | monthly re-selection + NDX storm regime | +23.7% | -19.8% | 1.26 | 1.19 | 58% | 62% | 31.12 |  |  |  |  |  |  |  |  |
|  | S&P 500 |  | +8.7% | -47.5% | 0.62 | 0.18 | 63% | 0% |  |  |  |  |  |  |  |  |  |
|  | S&P 500 + NDX storm regime |  | +11.0% | -19.1% | 0.89 | 0.58 | 57% | 41% |  |  |  |  |  |  |  |  |  |

## B. Weights — is 20/15/15/10/15/10 the right vector?

**Rule (Raul, 31 Dec 2026): maximise CAGR subject to max drawdown no worse than -30% — overall and in each half of the sample; lower drawdown preferred.** 40 random weight vectors, 27 structured ones and 180 refinements around the best feasible ones; the event-driven structure is scored for the structured vectors and a shortlist of 68. 'NDX storm-warning regime' = Raul's locked NDX strategy exposure (clip 0–1) applied day by day. Weights are level / durability / profitability / ROIC / earnings quality / balance sheet, shares of 100. Estimate revisions are not in the backtest. Half A = before 2017-06-30, half B = after. 229 months.


**Winner under the rule, by structure:**

| Structure | Feasible vectors | Winner | Weights | CAGR | MaxDD | CAGR A / B | MaxDD A / B | Neighbours feasible | Neighbours CAGR mean | Current weights: CAGR | Current weights: MaxDD |
|---|---|---|---|---:|---:|---|---|---:|---:|---:|---:|
| Monthly re-selection (weights only) | 25 of 247 | refined from random 11 #19 | 0/42/21/18/0/19 | +23.4% | -24.2% | +21.1% / +25.7% | -24.2% / -24.2% | 67% | +22.1% | +20.9% | -42.4% |
| Monthly re-selection + NDX storm-warning regime | 184 of 247 | refined from Best under cap (2007 run): 16/65/6/0/12/1 #12 | 15/62/13/0/10/0 | +28.8% | -27.0% | +23.3% / +34.7% | -18.8% / -27.0% | 59% | +27.1% | +23.6% | -26.3% |
| Event-driven email rule (new buy state → Caution/Exit) | 3 of 95 | refined from random 11 #19 | 0/42/21/18/0/19 | +21.3% | -28.2% | +18.8% / +23.9% | -28.2% / -22.0% | 33% | +20.0% | +20.3% | -39.2% |
| Event-driven email rule + NDX storm-warning regime | 94 of 95 | Growth only (level+durability) | 50/50/0/0/0/0 | +27.1% | -24.7% | +21.8% / +32.5% | -19.3% / -24.7% |  |  | +21.8% | -24.1% |

_Neighbours = vectors within 20 points of the winner (flat-hill check: a robust optimum has feasible neighbours with similar CAGR)._


Range across all vectors (monthly, weights only): CAGR +15.2% … +27.4%; max DD -65.7% … -22.5%. Current weights sit at the 85th percentile on CAGR and the 55th on drawdown among the random vectors.


**Monthly re-selection (weights only) — top 8 by CAGR among vectors that respect the cap:**

| name | CAGR | MaxDD | CAGR_A | CAGR_B | MaxDD_A | MaxDD_B | 12M beat S&P | P(-30%) | w_growth_level | w_growth_durability | w_profitability | w_returns_on_capital | w_earnings_quality | w_balance_sheet |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| refined from random 11 #19 | +23.4% | -24.2% | +21.1% | +25.7% | -24.2% | -24.2% | 58% | 7% | 0% | 42% | 21% | 18% | 0% | 19% |
| random 11 | +23.0% | -25.5% | +21.3% | +24.7% | -24.4% | -25.5% | 59% | 7% | 3% | 45% | 16% | 16% | 0% | 20% |
| refined from random 11 #6 | +22.7% | -24.8% | +19.7% | +25.8% | -24.8% | -23.9% | 59% | 7% | 1% | 48% | 15% | 18% | 0% | 17% |
| refined from random 11 #2 | +22.1% | -29.1% | +19.0% | +25.4% | -29.1% | -24.6% | 58% | 8% | 0% | 56% | 14% | 7% | 0% | 23% |
| refined from random 11 #1 | +22.0% | -27.5% | +18.5% | +25.6% | -27.5% | -26.3% | 58% | 7% | 5% | 43% | 13% | 19% | 4% | 16% |
| refined from random 11 #27 | +21.9% | -26.8% | +20.1% | +23.8% | -26.8% | -25.5% | 58% | 7% | 0% | 46% | 19% | 18% | 0% | 18% |
| refined from random 11 #17 | +21.9% | -28.7% | +19.8% | +24.1% | -26.0% | -28.7% | 59% | 7% | 8% | 43% | 12% | 18% | 0% | 20% |
| refined from random 11 #23 | +21.7% | -26.9% | +18.9% | +24.6% | -26.9% | -23.9% | 58% | 7% | 0% | 48% | 15% | 18% | 0% | 18% |

**Monthly re-selection + NDX storm-warning regime — top 8 by CAGR among vectors that respect the cap:**

| name | CAGR_brk | MaxDD_brk | CAGR_A_brk | CAGR_B_brk | MaxDD_A_brk | MaxDD_B_brk | 12M beat S&P | P(-30%) | w_growth_level | w_growth_durability | w_profitability | w_returns_on_capital | w_earnings_quality | w_balance_sheet |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| refined from Best under cap (2007 run): 16/65/6/0/12/1 #12 | +28.8% | -27.0% | +23.3% | +34.7% | -18.8% | -27.0% | 59% | 10% | 15% | 62% | 13% | 0% | 10% | 0% |
| refined from Best under cap (2007 run): 16/65/6/0/12/1 #13 | +28.5% | -24.6% | +21.8% | +35.6% | -18.8% | -24.6% | 59% | 10% | 16% | 63% | 9% | 0% | 12% | 0% |
| refined from random 21 #9 | +28.4% | -27.7% | +23.0% | +34.1% | -19.3% | -27.7% | 60% | 10% | 19% | 54% | 11% | 6% | 10% | 0% |
| refined from Best under cap (2007 run): 16/65/6/0/12/1 #29 | +28.1% | -25.7% | +21.5% | +35.1% | -19.4% | -25.7% | 59% | 10% | 21% | 58% | 6% | 3% | 11% | 0% |
| refined from Best under cap (2007 run): 16/65/6/0/12/1 #20 | +27.7% | -26.8% | +21.2% | +34.4% | -19.4% | -26.8% | 59% | 10% | 12% | 66% | 8% | 0% | 12% | 1% |
| Proposed 30/30/10/0/20/10 | +27.5% | -28.5% | +20.9% | +34.4% | -19.0% | -28.5% | 59% | 9% | 30% | 30% | 10% | 0% | 20% | 10% |
| refined from Best under cap (2007 run): 16/65/6/0/12/1 #24 | +27.5% | -27.6% | +20.1% | +35.3% | -22.2% | -27.6% | 59% | 10% | 8% | 58% | 6% | 0% | 28% | 0% |
| refined from Best under cap (2007 run): 16/65/6/0/12/1 #11 | +27.5% | -27.9% | +20.5% | +34.9% | -19.4% | -27.9% | 59% | 10% | 15% | 60% | 6% | 0% | 18% | 0% |

**Event-driven email rule (new buy state → Caution/Exit) — top 8 by CAGR among vectors that respect the cap:**

| name | CAGR_ev | MaxDD_ev | CAGR_A_ev | CAGR_B_ev | MaxDD_A_ev | MaxDD_B_ev | 12M beat S&P | P(-30%) | w_growth_level | w_growth_durability | w_profitability | w_returns_on_capital | w_earnings_quality | w_balance_sheet |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| refined from random 11 #19 | +21.3% | -28.2% | +18.8% | +23.9% | -28.2% | -22.0% | 58% | 7% | 0% | 42% | 21% | 18% | 0% | 19% |
| refined from random 11 #27 | +21.1% | -27.3% | +19.4% | +22.8% | -27.3% | -22.9% | 58% | 7% | 0% | 46% | 19% | 18% | 0% | 18% |
| refined from random 11 #17 | +20.5% | -27.3% | +18.7% | +22.2% | -27.3% | -26.8% | 59% | 7% | 8% | 43% | 12% | 18% | 0% | 20% |

**Event-driven email rule + NDX storm-warning regime — top 8 by CAGR among vectors that respect the cap:**

| name | CAGR_evb | MaxDD_evb | CAGR_A_evb | CAGR_B_evb | MaxDD_A_evb | MaxDD_B_evb | 12M beat S&P | P(-30%) | w_growth_level | w_growth_durability | w_profitability | w_returns_on_capital | w_earnings_quality | w_balance_sheet |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Growth only (level+durability) | +27.1% | -24.7% | +21.8% | +32.5% | -19.3% | -24.7% | 59% | 10% | 50% | 50% | 0% | 0% | 0% | 0% |
| refined from Best under cap (2007 run): 16/65/6/0/12/1 #11 | +26.6% | -28.7% | +20.7% | +32.8% | -17.0% | -28.7% | 59% | 10% | 15% | 60% | 6% | 0% | 18% | 0% |
| refined from Best under cap (2007 run): 16/65/6/0/12/1 #17 | +26.4% | -28.7% | +21.2% | +31.8% | -18.3% | -28.7% | 59% | 10% | 15% | 63% | 4% | 0% | 18% | 0% |
| refined from Best under cap (2007 run): 16/65/6/0/12/1 #23 | +26.2% | -24.4% | +22.7% | +29.9% | -16.1% | -24.4% | 58% | 11% | 15% | 75% | 1% | 0% | 8% | 0% |
| refined from random 21 #2 | +26.2% | -25.0% | +22.6% | +29.9% | -16.5% | -25.0% | 59% | 11% | 21% | 71% | 0% | 2% | 6% | 0% |
| refined from Best under cap (2007 run): 16/65/6/0/12/1 #22 | +25.9% | -27.8% | +21.9% | +30.1% | -16.8% | -27.8% | 58% | 10% | 10% | 75% | 3% | 0% | 12% | 0% |
| random 31 | +25.9% | -23.3% | +23.0% | +28.9% | -16.3% | -23.3% | 59% | 11% | 17% | 77% | 2% | 2% | 1% | 2% |
| refined from random 21 #9 | +25.8% | -23.6% | +24.0% | +27.6% | -16.8% | -23.6% | 60% | 10% | 19% | 54% | 11% | 6% | 10% | 0% |

**Structured vectors and the proposed candidates, all four structures** (CAGR / max DD):

| name | weights | Monthly | Monthly + regime | Event-driven | Event-driven + regime | Meets cap (ev + regime) | Win rate (ev + regime) | Trades (ev) |
|---|---|---|---|---|---|---|---:|---:|
| Growth only (level+durability) | 50/50/0/0/0/0 | +26.6% / -41.7% | +28.5% / -31.2% | +25.8% / -45.2% | +27.1% / -24.7% | yes | 48% | 521 |
| Best under cap (2007 run): 16/65/6/0/12/1 | 16/65/6/0/12/1 | +24.5% / -53.2% | +27.4% / -26.8% | +24.7% / -43.5% | +25.5% / -26.1% | yes | 50% | 528 |
| Only growth_durability | 0/100/0/0/0/0 | +24.4% / -51.0% | +25.3% / -28.1% | +24.3% / -42.9% | +25.2% / -22.7% | yes | 49% | 519 |
| Growth + earnings quality | 33/33/0/0/33/0 | +20.9% / -65.7% | +27.2% / -32.1% | +21.9% / -59.3% | +25.0% / -31.6% | no | 47% | 553 |
| Proposed 30/30/10/0/20/10 | 30/30/10/0/20/10 | +25.0% / -54.2% | +27.5% / -28.5% | +23.8% / -44.7% | +24.8% / -26.7% | yes | 48% | 540 |
| Durability-heavy 20/40/10/0/20/10 | 20/40/10/0/20/10 | +23.3% / -51.5% | +25.6% / -28.7% | +22.7% / -48.4% | +24.0% / -27.6% | yes | 48% | 540 |
| Durability-led, all six: 15/50/10/5/15/5 | 15/50/10/5/15/5 | +23.0% / -51.9% | +25.7% / -30.2% | +23.0% / -43.5% | +23.8% / -26.2% | yes | 48% | 536 |
| Only growth_level | 100/0/0/0/0/0 | +22.7% / -43.4% | +26.1% / -34.4% | +20.7% / -44.5% | +23.8% / -29.3% | yes | 49% | 510 |
| All-six floor 5: 22/35/24/6/7/6 | 22/35/24/6/7/6 | +23.4% / -40.5% | +25.1% / -27.6% | +21.5% / -38.8% | +23.3% / -21.4% | yes | 47% | 523 |
| All-six, durability 45: 20/45/10/5/10/10 | 20/45/10/5/10/10 | +21.0% / -53.1% | +24.5% / -32.4% | +21.4% / -42.2% | +22.6% / -27.6% | yes | 47% | 540 |
| All-six, EQ-heavy: 34/11/7/11/23/13 | 34/11/7/11/23/13 | +20.6% / -53.5% | +24.7% / -26.3% | +20.6% / -45.3% | +22.6% / -22.4% | yes | 48% | 546 |
| All-six, durability tilt: 20/40/10/5/15/10 | 20/40/10/5/15/10 | +21.1% / -52.7% | +24.6% / -30.4% | +21.1% / -42.7% | +22.6% / -24.4% | yes | 47% | 540 |
| Current without earnings quality | 29/21/21/14/0/14 | +20.1% / -42.7% | +21.9% / -26.5% | +20.0% / -38.5% | +22.3% / -21.2% | yes | 49% | 520 |
| All-six, growth tilt: 30/30/10/5/15/10 | 30/30/10/5/15/10 | +21.9% / -51.0% | +25.0% / -29.3% | +21.0% / -42.1% | +22.1% / -24.4% | yes | 46% | 538 |
| Current (20/15/15/10/15/10) | 24/18/18/12/18/12 | +20.9% / -42.4% | +23.6% / -26.3% | +20.3% / -39.2% | +21.8% / -24.1% | yes | 48% | 548 |
| All-six floor 8: 20/23/21/11/13/11 | 20/23/21/11/13/11 | +21.0% / -44.5% | +23.5% / -25.4% | +20.7% / -34.0% | +21.3% / -22.2% | yes | 46% | 542 |
| All-six, floor 10: 25/25/10/10/20/10 | 25/25/10/10/20/10 | +18.2% / -54.7% | +22.4% / -28.9% | +18.9% / -44.1% | +21.0% / -24.6% | yes | 45% | 544 |
| Only earnings_quality | 0/0/0/0/100/0 | +17.8% / -49.2% | +19.6% / -28.5% | +19.0% / -40.2% | +20.8% / -28.7% | yes | 51% | 572 |
| Proposed-lite 25/25/15/5/20/10 | 25/25/15/5/20/10 | +17.8% / -53.0% | +21.9% / -29.9% | +18.0% / -44.0% | +20.7% / -27.6% | yes | 46% | 541 |
| Equal weights | 17/17/17/17/17/17 | +18.2% / -38.8% | +19.6% / -23.9% | +19.4% / -35.4% | +20.6% / -24.2% | yes | 49% | 545 |
| Current, growth doubled | 33/25/12/8/12/8 | +20.3% / -43.4% | +23.7% / -27.8% | +18.1% / -40.7% | +20.5% / -26.0% | yes | 45% | 533 |
| Proposed, ROIC kept 30/25/10/5/20/10 | 30/25/10/5/20/10 | +19.2% / -54.9% | +22.9% / -29.9% | +18.6% / -44.2% | +20.3% / -26.5% | yes | 47% | 551 |
| Current, quality doubled | 17/12/25/17/12/17 | +19.2% / -41.1% | +20.2% / -26.7% | +18.2% / -36.9% | +19.7% / -24.5% | yes | 49% | 545 |
| Only balance_sheet | 0/0/0/0/0/100 | +16.6% / -35.8% | +18.3% / -23.0% | +19.3% / -34.6% | +19.5% / -21.7% | yes | 53% | 502 |
| Quality only (profit+ROIC+balance) | 0/0/33/33/0/33 | +16.9% / -22.5% | +16.1% / -20.7% | +15.7% / -45.0% | +17.6% / -20.7% | yes | 51% | 478 |
| Only profitability | 0/0/100/0/0/0 | +17.5% / -31.5% | +17.1% / -19.1% | +15.7% / -33.7% | +17.3% / -19.8% | yes | 50% | 522 |
| Only returns_on_capital | 0/0/0/100/0/0 | +16.5% / -32.3% | +17.1% / -29.8% | +13.7% / -48.8% | +15.0% / -26.3% | yes | 52% | 451 |

**Calendar years — recommended structure (event-driven + NDX storm-warning regime): winner vs current weights, and today's monthly rule, vs S&P:**

| Year | Winner (ev + regime) | Current weights (ev + regime) | Current weights, monthly, no regime | S&P 500 | Months |
|---|---:|---:|---:|---:|---:|
| 2008 | +0.0% | +0.0% | -47.1% | -38.5% | 12 |
| 2009 | +25.2% | +38.0% | +54.8% | +23.5% | 12 |
| 2010 | +47.0% | +55.4% | +54.2% | +12.8% | 12 |
| 2011 | +2.7% | +9.9% | +5.8% | -0.0% | 12 |
| 2012 | +10.5% | +7.0% | -2.0% | +13.4% | 12 |
| 2013 | +56.4% | +50.0% | +54.5% | +29.6% | 12 |
| 2014 | +25.8% | +24.2% | +28.6% | +11.4% | 12 |
| 2015 | +15.1% | -2.0% | +4.0% | -0.7% | 12 |
| 2016 | +3.3% | +3.3% | +4.8% | +9.5% | 12 |
| 2017 | +61.5% | +50.4% | +50.3% | +19.4% | 12 |
| 2018 | +25.4% | +5.9% | +12.1% | -6.2% | 12 |
| 2019 | +58.2% | +36.9% | +41.2% | +28.9% | 12 |
| 2020 | +90.7% | +51.8% | +54.6% | +16.3% | 12 |
| 2021 | +27.0% | +35.4% | +35.5% | +26.9% | 12 |
| 2022 | -17.6% | -14.3% | -23.2% | -19.4% | 12 |
| 2023 | +35.8% | +28.1% | +39.7% | +24.2% | 12 |
| 2024 | +46.9% | +38.1% | +45.5% | +23.3% | 12 |
| 2025 | +25.0% | +17.4% | +36.3% | +16.4% | 12 |
| 2026 | +21.6% | +11.5% | +23.6% | +5.6% | 12 |
| 2027 | +0.0% | +0.0% | +0.0% | +0.0% | 1 |

Years ahead of the S&P (full years): Winner (ev + regime) 17 of 19, Current weights (ev + regime) 16 of 19, Current weights, monthly, no regime 15 of 19.


**Which sub-scores move the outcome** (Spearman correlation of a sub-score's weight with the outcome across the random vectors, monthly structure; positive = more weight helps):

| Sub-score | vs CAGR | vs MaxDD (shallower) | vs beat rate | vs P(−30%) (fewer) |
|---|---:|---:|---:|---:|
| growth_level | 0.07 | -0.24 | -0.01 | -0.25 |
| growth_durability | 0.60 | 0.08 | -0.16 | -0.60 |
| profitability | -0.18 | -0.09 | -0.53 | 0.01 |
| returns_on_capital | -0.09 | 0.36 | 0.06 | 0.35 |
| earnings_quality | -0.04 | -0.45 | 0.19 | -0.01 |
| balance_sheet | -0.47 | 0.60 | 0.57 | 0.58 |

## C. Exclusions — what the banks, insurers, REITs, energy, utilities and commodity names would have done

Every name with fundamentals was scored a second time with the sector/industry exclusions switched off (size and history gates kept). 'In top decile (no exclusions)' = the excluded names that would have ranked in the top decile.

| Group | Names per month (excluded) | Share of months-rows in top decile | n | 12M excess mean | 12M excess median | 12M beat S&P | P(+50%) | P(-30%) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Utilities | 27.66 | 1% | 64 | -1.7% | -11.1% | 34% | 8% | 2% |
| Energy | 19.60 | 10% | 454 | +4.4% | -1.7% | 48% | 18% | 11% |
| REITs / real estate | 18.91 | 5% | 233 | +0.2% | -0.5% | 48% | 3% | 5% |
| Metals & mining | 8.04 | 12% | 181 | +1.1% | -5.2% | 44% | 15% | 14% |
| Other excluded industry | 3.00 | 0% | 2 | -30.2% | -30.2% | 0% | 0% | 0% |
| Airlines | 1.99 | 0% | 0 |  |  |  |  |  |
| Tobacco | 1.95 | 3% | 13 | +7.6% | +7.2% | 77% | 0% | 8% |
| Chemicals | 1.29 | 7% | 22 | +21.0% | +28.0% | 86% | 36% | 0% |
| Agricultural inputs | 1.00 | 29% | 58 | -6.4% | -13.5% | 31% | 10% | 17% |
| Included names in the top decile (current rule) |  |  | 6678 | +14.9% | +7.8% | 60% | 23% | 7% |
| All excluded names that would rank top decile | 83.44 | 6% | 1027 | +2.2% | -2.1% | 46% | 13% | 10% |

**Portfolios:**

| Portfolio | CAGR | MaxDD | Sharpe | Hit months | Avg names | Share excluded-group names |
|---|---:|---:|---:|---:|---:|---:|
| Top decile ∩ buy state — exclusions ON (current) | +21.1% | -42.4% | 1.00 | 63% | 13.16 | 0% |
| Top decile ∩ buy state — exclusions OFF | +20.8% | -44.7% | 1.02 | 62% | 17.85 | 9% |
| Top decile, any state — exclusions ON | +22.6% | -45.2% | 1.07 | 65% | 31.12 | 0% |
| Top decile, any state — exclusions OFF | +20.8% | -47.0% | 1.06 | 64% | 44.08 | 11% |

## D. Circuit breaker — Raul's Tape Circuit Breaker (TCB-lite) as exit and as regime filter

TCB-lite per stock: shock (≤ −8% / −3σ day in 15 sessions), drawdown ≤ −20% from the 250-day high, distribution (≥4 heavy-volume down days in 20), trend break (close < SMA50, SMA50 falling, SMA20 < SMA50); L2 = three components or shock+drawdown or ≤ −30%; L3 = L2 with trend break or stop-out; ratchets up, resets after 10 closes above SMA50 inside −15%. BREAKING and Distribution v2 are not replicated.

**Monthly re-selection with the breaker as an extra filter:**

| Portfolio | CAGR | MaxDD | Sharpe | Calmar | Hit months | Avg names |
|---|---:|---:|---:|---:|---:|---:|
| Top decile ∩ buy state (current) | +21.1% | -42.4% | 1.00 | 0.50 | 63% | 13.16 |
| … and TCB < L2 | +21.1% | -40.9% | 1.00 | 0.52 | 62% | 12.84 |
| … and TCB < L3 | +21.8% | -40.9% | 1.02 | 0.53 | 61% | 12.95 |
| Top decile, not Caution/Exit (hold through Base) | +23.1% | -38.9% | 1.09 | 0.60 | 66% | 18.42 |
| Top decile, TCB < L2 instead of the states | +20.2% | -45.4% | 1.01 | 0.45 | 64% | 21.15 |
| Top decile, TCB < L3 instead of the states | +20.5% | -45.4% | 1.01 | 0.45 | 65% | 21.49 |
| Top decile, not Caution/Exit and TCB < L2 | +21.9% | -35.4% | 1.06 | 0.62 | 64% | 17.29 |

(The position-level comparison — exit on Caution/Exit vs TCB L2 vs TCB L3 vs both — is in table A2 above.)


**Market-level breaker (whole portfolio to cash while the index breaker is on; the NDX storm-warning rows apply Raul's strategy exposure day by day):**

| Portfolio | Regime rule | CAGR | MaxDD | Sharpe | Hit months | Months in cash |
|---|---|---:|---:|---:|---:|---:|
| Top decile ∩ buy state | none | +21.1% | -42.4% | 1.00 | 63% | 0 |
| Top decile ∩ buy state | S&P TCB ≥ L2 → cash | +18.1% | -27.4% | 0.93 | 58% | 21 |
| Top decile ∩ buy state | S&P TCB ≥ L3 → cash | +18.1% | -27.4% | 0.93 | 58% | 21 |
| Top decile ∩ buy state | S&P below 200-DMA → cash | +17.8% | -26.6% | 1.06 | 51% | 55 |
| S&P 500 | none | +8.7% | -47.5% | 0.62 | 63% | 0 |
| S&P 500 | S&P TCB ≥ L2 → cash | +8.3% | -24.8% | 0.67 | 57% | 21 |
| S&P 500 | S&P TCB ≥ L3 → cash | +8.3% | -24.8% | 0.67 | 57% | 21 |
| S&P 500 | S&P below 200-DMA → cash | +8.0% | -23.3% | 0.80 | 50% | 55 |
| Event-driven: new buy state → Caution/Exit | none | +19.8% | -39.2% | 1.00 | 62% | 0 |
| Event-driven: new buy state → Caution/Exit | S&P TCB ≥ L2 → cash | +16.9% | -23.8% | 0.96 | 57% | 21 |
| Event-driven: new buy state → Caution/Exit | S&P TCB ≥ L3 → cash | +16.9% | -23.8% | 0.96 | 57% | 21 |
| Event-driven: new buy state → Caution/Exit | S&P below 200-DMA → cash | +15.2% | -26.4% | 1.01 | 50% | 55 |
| Top decile ∩ buy state | NDX storm-warning strategy exposure, applied daily | +23.7% | -24.8% | 1.18 | 58% | 31 |
| S&P 500 | NDX storm-warning strategy exposure, applied daily | +11.0% | -19.1% | 0.89 | 57% | 31 |
| Event-driven: new buy state → Caution/Exit | NDX storm-warning strategy exposure, applied daily | +21.5% | -23.7% | 1.15 | 58% | 31 |
| Top decile ∩ buy state | NDX storm-warning, all-or-nothing, applied daily | +24.1% | -23.3% | 1.20 | 58% | 31 |

**Where the two systems agree** (share of month-rows in each of our states by TCB level):

| State | L0 | L1 | L2 | L3 |
|---|---:|---:|---:|---:|
| Exit | 4% | 21% | 1% | 74% |
| Caution | 39% | 39% | 1% | 21% |
| Ignition | 75% | 19% | 0% | 6% |
| Pullback-buy | 39% | 48% | 3% | 10% |
| Breakout | 90% | 6% | 0% | 4% |
| Confirmed trend | 80% | 18% | 1% | 2% |
| Base | 63% | 28% | 1% | 9% |

## F. Financials lane — banks, insurers, brokers scored on growth, beats, returns on capital and dilution

Names scored in the lane: 42 per month-end on average; 2.1 in the top decile and a buy state.

**Per pick, 12 months, no exit rule:**

| Selection | n | 12M excess mean | 12M excess median | 12M beat S&P | P(+50%) | P(+100%) | P(-30%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Lane, all scored (base rate) | 9027 | +3.8% | +1.9% | 54% | 10% | 2% | 4% |
| Lane top quintile | 1933 | +4.6% | +2.6% | 55% | 9% | 2% | 4% |
| Lane top decile | 1011 | +5.5% | +1.7% | 53% | 11% | 3% | 4% |
| Lane top decile ∩ buy state | 326 | +1.9% | -0.8% | 48% | 9% | 1% | 4% |
| Lane top quintile ∩ buy state | 583 | +1.5% | +1.0% | 52% | 7% | 1% | 4% |
| Core top decile ∩ buy state (reference) | 2796 | +15.0% | +7.7% | 59% | 22% | 6% | 8% |

**Portfolios:**

| Portfolio | CAGR | MaxDD | Sharpe | Hit months | Avg names | Trades | Win rate | Avg trade | Avg months held |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Lane top decile ∩ buy state | +12.8% | -24.4% | 0.59 | 39% | 2.11 |  |  |  |  |
| Lane top quintile ∩ buy state | +10.9% | -37.1% | 0.60 | 50% | 3.20 |  |  |  |  |
| Lane top decile, not Caution/Exit | +12.8% | -44.3% | 0.63 | 54% | 3.09 |  |  |  |  |
| Lane, all scored, equal weight | +11.8% | -60.7% | 0.63 | 63% | 42.08 |  |  |  |  |
| Core top decile ∩ buy state (reference) | +21.1% | -42.4% | 1.00 | 63% | 13.16 |  |  |  |  |
| Core + lane top deciles ∩ buy state (one portfolio) | +20.1% | -43.2% | 0.98 | 63% | 14.67 |  |  |  |  |
| Event-driven: lane top decile, new buy state → Caution or Exit (current) | +19.4% | -32.2% | 0.78 | 49% | 3.02 | 80 | 46% | +12.9% | 7.10 |
| Event-driven: lane top decile, new buy state → Caution/Exit or TCB L2 | +19.8% | -32.2% | 0.79 | 49% | 2.97 | 81 | 46% | +13.0% | 6.90 |
| Event-driven: lane top decile, new buy state → TCB L3 (sell) | +18.6% | -25.5% | 0.85 | 56% | 6.26 | 62 | 63% | +32.2% | 20.48 |

**Most frequent lane names in the top decile and a buy state:**

| Ticker | Months | First | Last | Avg 12M return |
|---|---:|---|---|---:|
| ACGL | 27 | 2010-02 | 2024-09 | +5.8% |
| PGR | 23 | 2009-12 | 2020-10 | +20.7% |
| BNY | 22 | 2013-02 | 2026-04 | +50.9% |
| LPLA | 22 | 2013-05 | 2025-07 | +1.7% |
| FCNCA | 21 | 2018-04 | 2024-07 | +27.6% |
| NU | 19 | 2023-06 | 2026-01 | +11.5% |
| IBKR | 18 | 2008-06 | 2026-07 | +21.3% |
| BAP | 18 | 2009-07 | 2017-02 | +18.8% |
| EG | 17 | 2009-09 | 2021-05 | +13.3% |
| ALL | 16 | 2013-02 | 2026-08 | +2.6% |
| WRB | 14 | 2010-05 | 2022-12 | +3.9% |
| CINF | 12 | 2013-11 | 2022-03 | -5.1% |
| FUTU | 12 | 2020-05 | 2025-10 | +67.8% |
| MKL | 11 | 2010-03 | 2023-09 | +5.4% |
| AFL | 10 | 2008-05 | 2013-01 | +6.4% |
| SCHW | 10 | 2017-01 | 2018-05 | -5.4% |
| AJG | 8 | 2011-02 | 2016-06 | +12.0% |
| TRV | 8 | 2009-10 | 2017-10 | +7.0% |
| GS | 6 | 2013-09 | 2024-10 | +40.6% |
| CFG | 6 | 2017-01 | 2018-03 | -7.3% |

## E. Coverage by year

| Year | Tickers with prices | With fundamentals (any status) | Scored | Avg scored per month-end | Avg top decile ∩ buy per month-end |
|---|---:|---:|---:|---:|---:|
| 2007 | 1296 | 358 | 232 | 232.00 | 10.00 |
| 2008 | 1352 | 383 | 262 | 256.33 | 5.33 |
| 2009 | 1370 | 391 | 267 | 263.92 | 11.88 |
| 2010 | 1408 | 396 | 276 | 272.42 | 13.42 |
| 2011 | 1446 | 409 | 286 | 281.92 | 10.75 |
| 2012 | 1462 | 412 | 288 | 286.17 | 9.58 |
| 2013 | 1481 | 424 | 299 | 293.42 | 14.17 |
| 2014 | 1499 | 431 | 306 | 303.33 | 16.08 |
| 2015 | 1526 | 437 | 311 | 309.58 | 12.33 |
| 2016 | 1561 | 447 | 321 | 317.17 | 9.67 |
| 2017 | 1586 | 454 | 326 | 323.92 | 18.50 |
| 2018 | 1615 | 461 | 333 | 330.00 | 15.25 |
| 2019 | 1646 | 470 | 341 | 336.58 | 11.00 |
| 2020 | 1669 | 482 | 350 | 346.08 | 15.42 |
| 2021 | 1705 | 496 | 361 | 355.00 | 18.08 |
| 2022 | 1743 | 507 | 370 | 366.17 | 5.00 |
| 2023 | 1758 | 510 | 372 | 370.75 | 16.83 |
| 2024 | 1772 | 512 | 374 | 373.17 | 19.75 |
| 2025 | 1786 | 517 | 379 | 377.33 | 14.42 |
| 2026 | 1796 | 521 | 382 | 380.92 | 10.00 |

## L. Current lists — what each rule holds at 2026-12-31 (core lane, 382 scored names)

Growth composite = level + durability (50/50); quality composite = profitability 25 / ROIC 5 / earnings quality 5 (the balance sheet left out). Percentiles are within the scored core universe at that date; a later stage re-ranks among the survivors of the previous one. 'Positions' = the list's names that were in a buy state at that close (the daily engine then buys once the state has held five sessions).


**G10.Q75** — growth top 10% of 382 → 39 → quality top 75% of 39 → 30; in a buy state: 4

| Ticker | Sector | State | Growth pct | Quality pct | Level | Durability | Profitability | ROIC | Earn. quality | Rev growth TTM | Gross margin | ROIC (raw) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ALAB | Technology | Exit | 100 | 85 | 99 | 100 | 64 | 54 | 87 | +115% | +74% | +18% |
| AVGO | Technology | Caution | 99 | 90 | 96 | 98 | 77 | 77 | 15 | +67% | +69% | +31% |
| APH | Technology | Caution | 99 | 82 | 95 | 97 | 58 | 70 | 83 | +58% | +39% | +24% |
| PLTR | Technology | Confirmed trend * | 99 | 99 | 97 | 94 | 94 | 80 | 84 | +87% | +85% | +34% |
| ANET | Technology | Confirmed trend * | 98 | 79 | 92 | 99 | 55 | 76 | 84 | +41% | +63% | +29% |
| MPWR | Technology | Caution | 98 | 67 | 92 | 98 | 54 | 75 | 50 | +40% | +55% | +27% |
| STX | Technology | Exit | 98 | 97 | 92 | 98 | 80 | 97 | 67 | +44% | +50% | +95% |
| LITE | Technology | Exit | 98 | 76 | 96 | 93 | 65 | 44 | 51 | +103% | +46% | +14% |
| VRT | Industrials | Exit | 97 | 93 | 90 | 99 | 71 | 94 | 59 | +35% | +38% | +40% |
| 2330.TW | Technology | Exit | 97 | 96 | 90 | 98 | 82 | 86 | 31 | +36% | +66% | +51% |
| FIX | Industrials | Exit | 97 | 91 | 94 | 94 | 60 | 100 | 92 | +51% | +26% | +107% |
| SNOW | Technology | Caution | 96 | 64 | 89 | 97 | 64 | 1 | 67 | +36% | +67% | -27% |
| LRCX | Technology | Exit | 96 | 87 | 86 | 99 | 67 | 94 | 36 | +33% | +51% | +75% |
| AFRM | Financial Services | Caution | 96 | 90 | 88 | 98 | 75 | 10 | 98 | +30% | +71% | +4% |
| SOFI | Financial Services | Exit | 95 | 58 | 90 | 94 | 57 | 14 | 72 | +38% | +77% | +6% |
| SMCI | Technology | Exit | 95 | 46 | 99 | 84 | 38 | 64 | 79 | +156% | +12% | +21% |
| APP | Communication Services | Base | 94 | 99 | 93 | 87 | 94 | 100 | 51 | +46% | +89% | +128% |
| NVDA | Technology | Exit | 94 | 99 | 98 | 82 | 86 | 91 | 75 | +93% | +75% | +69% |
| MU | Technology | Exit | 93 | 100 | 100 | 77 | 97 | 96 | 72 | +333% | +85% | +91% |
| CRWD | Technology | Confirmed trend * | 93 | 85 | 83 | 93 | 80 | 5 | 54 | +26% | +75% | -3% |
| IOT | Technology | Confirmed trend * | 93 | 78 | 86 | 89 | 62 | 14 | 98 | +30% | +77% | +3% |
| CRDO | Technology | Exit | 92 | 73 | 98 | 77 | 63 | 58 | 38 | +134% | +66% | +18% |
| INSM | Healthcare | Base | 92 | 61 | 99 | 76 | 71 | 2 | 19 | +240% | +84% | -40% |
| DELL | Technology | Exit | 92 | 51 | 93 | 81 | 33 | 90 | 99 | +72% | +20% | +65% |
| DDOG | Technology | Exit | 92 | 82 | 87 | 87 | 69 | 10 | 92 | +33% | +80% | +1% |
| SNDK | Technology | Exit | 91 | 100 | 99 | 74 | 96 | 100 | 90 | +272% | +80% | +126% |
| RDDT | Communication Services | Exit | 91 | 98 | 95 | 78 | 84 | 90 | 90 | +62% | +92% | +32% |
| BE | Industrials | Exit | 91 | 75 | 97 | 76 | 49 | 73 | 99 | +111% | +32% | +20% |
| HPE | Technology | Exit | 90 | 62 | 86 | 86 | 58 | 30 | 63 | +36% | +38% | +9% |
| ISRG | Healthcare | Base | 90 | 80 | 77 | 94 | 56 | 70 | 86 | +20% | +67% | +20% |

**G15.Q75.G67** — growth top 15% of 382 → 58 → quality top 75% of 58 → 44 → growth top 67% of 44 → 30; in a buy state: 4

| Ticker | Sector | State | Growth pct | Quality pct | Level | Durability | Profitability | ROIC | Earn. quality | Rev growth TTM | Gross margin | ROIC (raw) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ALAB | Technology | Exit | 100 | 85 | 99 | 100 | 64 | 54 | 87 | +115% | +74% | +18% |
| AVGO | Technology | Caution | 99 | 90 | 96 | 98 | 77 | 77 | 15 | +67% | +69% | +31% |
| RKLB | Industrials | Exit | 99 | 36 | 96 | 97 | 59 | 1 | 11 | +59% | +36% | -13% |
| APH | Technology | Caution | 99 | 82 | 95 | 97 | 58 | 70 | 83 | +58% | +39% | +24% |
| PLTR | Technology | Confirmed trend * | 99 | 99 | 97 | 94 | 94 | 80 | 84 | +87% | +85% | +34% |
| ANET | Technology | Confirmed trend * | 98 | 79 | 92 | 99 | 55 | 76 | 84 | +41% | +63% | +29% |
| MPWR | Technology | Caution | 98 | 67 | 92 | 98 | 54 | 75 | 50 | +40% | +55% | +27% |
| STX | Technology | Exit | 98 | 97 | 92 | 98 | 80 | 97 | 67 | +44% | +50% | +95% |
| LITE | Technology | Exit | 98 | 76 | 96 | 93 | 65 | 44 | 51 | +103% | +46% | +14% |
| VRT | Industrials | Exit | 97 | 93 | 90 | 99 | 71 | 94 | 59 | +35% | +38% | +40% |
| 2330.TW | Technology | Exit | 97 | 96 | 90 | 98 | 82 | 86 | 31 | +36% | +66% | +51% |
| FIX | Industrials | Exit | 97 | 91 | 94 | 94 | 60 | 100 | 92 | +51% | +26% | +107% |
| MRVL | Technology | Exit | 96 | 45 | 88 | 98 | 60 | 23 | 10 | +35% | +53% | +7% |
| SNOW | Technology | Caution | 96 | 64 | 89 | 97 | 64 | 1 | 67 | +36% | +67% | -27% |
| LRCX | Technology | Exit | 96 | 87 | 86 | 99 | 67 | 94 | 36 | +33% | +51% | +75% |
| AFRM | Financial Services | Caution | 96 | 90 | 88 | 98 | 75 | 10 | 98 | +30% | +71% | +4% |
| SOFI | Financial Services | Exit | 95 | 58 | 90 | 94 | 57 | 14 | 72 | +38% | +77% | +6% |
| SMCI | Technology | Exit | 95 | 46 | 99 | 84 | 38 | 64 | 79 | +156% | +12% | +21% |
| PWR | Industrials | Caution | 94 | 40 | 90 | 92 | 39 | 44 | 85 | +37% | +15% | +13% |
| APP | Communication Services | Base | 94 | 99 | 93 | 87 | 94 | 100 | 51 | +46% | +89% | +128% |
| NVDA | Technology | Exit | 94 | 99 | 98 | 82 | 86 | 91 | 75 | +93% | +75% | +69% |
| MU | Technology | Exit | 93 | 100 | 100 | 77 | 97 | 96 | 72 | +333% | +85% | +91% |
| CRWD | Technology | Confirmed trend * | 93 | 85 | 83 | 93 | 80 | 5 | 54 | +26% | +75% | -3% |
| IOT | Technology | Confirmed trend * | 93 | 78 | 86 | 89 | 62 | 14 | 98 | +30% | +77% | +3% |
| CRDO | Technology | Exit | 92 | 73 | 98 | 77 | 63 | 58 | 38 | +134% | +66% | +18% |
| INSM | Healthcare | Base | 92 | 61 | 99 | 76 | 71 | 2 | 19 | +240% | +84% | -40% |
| DELL | Technology | Exit | 92 | 51 | 93 | 81 | 33 | 90 | 99 | +72% | +20% | +65% |
| DDOG | Technology | Exit | 92 | 82 | 87 | 87 | 69 | 10 | 92 | +33% | +80% | +1% |
| SNDK | Technology | Exit | 91 | 100 | 99 | 74 | 96 | 100 | 90 | +272% | +80% | +126% |
| RDDT | Communication Services | Exit | 91 | 98 | 95 | 78 | 84 | 90 | 90 | +62% | +92% | +32% |

**G15.Q75.G50** — growth top 15% of 382 → 58 → quality top 75% of 58 → 44 → growth top 50% of 44 → 23; in a buy state: 3

| Ticker | Sector | State | Growth pct | Quality pct | Level | Durability | Profitability | ROIC | Earn. quality | Rev growth TTM | Gross margin | ROIC (raw) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ALAB | Technology | Exit | 100 | 85 | 99 | 100 | 64 | 54 | 87 | +115% | +74% | +18% |
| AVGO | Technology | Caution | 99 | 90 | 96 | 98 | 77 | 77 | 15 | +67% | +69% | +31% |
| RKLB | Industrials | Exit | 99 | 36 | 96 | 97 | 59 | 1 | 11 | +59% | +36% | -13% |
| APH | Technology | Caution | 99 | 82 | 95 | 97 | 58 | 70 | 83 | +58% | +39% | +24% |
| PLTR | Technology | Confirmed trend * | 99 | 99 | 97 | 94 | 94 | 80 | 84 | +87% | +85% | +34% |
| ANET | Technology | Confirmed trend * | 98 | 79 | 92 | 99 | 55 | 76 | 84 | +41% | +63% | +29% |
| MPWR | Technology | Caution | 98 | 67 | 92 | 98 | 54 | 75 | 50 | +40% | +55% | +27% |
| STX | Technology | Exit | 98 | 97 | 92 | 98 | 80 | 97 | 67 | +44% | +50% | +95% |
| LITE | Technology | Exit | 98 | 76 | 96 | 93 | 65 | 44 | 51 | +103% | +46% | +14% |
| VRT | Industrials | Exit | 97 | 93 | 90 | 99 | 71 | 94 | 59 | +35% | +38% | +40% |
| 2330.TW | Technology | Exit | 97 | 96 | 90 | 98 | 82 | 86 | 31 | +36% | +66% | +51% |
| FIX | Industrials | Exit | 97 | 91 | 94 | 94 | 60 | 100 | 92 | +51% | +26% | +107% |
| MRVL | Technology | Exit | 96 | 45 | 88 | 98 | 60 | 23 | 10 | +35% | +53% | +7% |
| SNOW | Technology | Caution | 96 | 64 | 89 | 97 | 64 | 1 | 67 | +36% | +67% | -27% |
| LRCX | Technology | Exit | 96 | 87 | 86 | 99 | 67 | 94 | 36 | +33% | +51% | +75% |
| AFRM | Financial Services | Caution | 96 | 90 | 88 | 98 | 75 | 10 | 98 | +30% | +71% | +4% |
| SOFI | Financial Services | Exit | 95 | 58 | 90 | 94 | 57 | 14 | 72 | +38% | +77% | +6% |
| SMCI | Technology | Exit | 95 | 46 | 99 | 84 | 38 | 64 | 79 | +156% | +12% | +21% |
| PWR | Industrials | Caution | 94 | 40 | 90 | 92 | 39 | 44 | 85 | +37% | +15% | +13% |
| APP | Communication Services | Base | 94 | 99 | 93 | 87 | 94 | 100 | 51 | +46% | +89% | +128% |
| NVDA | Technology | Exit | 94 | 99 | 98 | 82 | 86 | 91 | 75 | +93% | +75% | +69% |
| MU | Technology | Exit | 93 | 100 | 100 | 77 | 97 | 96 | 72 | +333% | +85% | +91% |
| CRWD | Technology | Confirmed trend * | 93 | 85 | 83 | 93 | 80 | 5 | 54 | +26% | +75% | -3% |

**G20.Q75.G50** — growth top 20% of 382 → 77 → quality top 75% of 77 → 58 → growth top 50% of 58 → 30; in a buy state: 4

| Ticker | Sector | State | Growth pct | Quality pct | Level | Durability | Profitability | ROIC | Earn. quality | Rev growth TTM | Gross margin | ROIC (raw) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ALAB | Technology | Exit | 100 | 85 | 99 | 100 | 64 | 54 | 87 | +115% | +74% | +18% |
| AVGO | Technology | Caution | 99 | 90 | 96 | 98 | 77 | 77 | 15 | +67% | +69% | +31% |
| APH | Technology | Caution | 99 | 82 | 95 | 97 | 58 | 70 | 83 | +58% | +39% | +24% |
| PLTR | Technology | Confirmed trend * | 99 | 99 | 97 | 94 | 94 | 80 | 84 | +87% | +85% | +34% |
| ANET | Technology | Confirmed trend * | 98 | 79 | 92 | 99 | 55 | 76 | 84 | +41% | +63% | +29% |
| MPWR | Technology | Caution | 98 | 67 | 92 | 98 | 54 | 75 | 50 | +40% | +55% | +27% |
| STX | Technology | Exit | 98 | 97 | 92 | 98 | 80 | 97 | 67 | +44% | +50% | +95% |
| LITE | Technology | Exit | 98 | 76 | 96 | 93 | 65 | 44 | 51 | +103% | +46% | +14% |
| VRT | Industrials | Exit | 97 | 93 | 90 | 99 | 71 | 94 | 59 | +35% | +38% | +40% |
| 2330.TW | Technology | Exit | 97 | 96 | 90 | 98 | 82 | 86 | 31 | +36% | +66% | +51% |
| FIX | Industrials | Exit | 97 | 91 | 94 | 94 | 60 | 100 | 92 | +51% | +26% | +107% |
| MRVL | Technology | Exit | 96 | 45 | 88 | 98 | 60 | 23 | 10 | +35% | +53% | +7% |
| SNOW | Technology | Caution | 96 | 64 | 89 | 97 | 64 | 1 | 67 | +36% | +67% | -27% |
| LRCX | Technology | Exit | 96 | 87 | 86 | 99 | 67 | 94 | 36 | +33% | +51% | +75% |
| AFRM | Financial Services | Caution | 96 | 90 | 88 | 98 | 75 | 10 | 98 | +30% | +71% | +4% |
| SOFI | Financial Services | Exit | 95 | 58 | 90 | 94 | 57 | 14 | 72 | +38% | +77% | +6% |
| SMCI | Technology | Exit | 95 | 46 | 99 | 84 | 38 | 64 | 79 | +156% | +12% | +21% |
| PWR | Industrials | Caution | 94 | 40 | 90 | 92 | 39 | 44 | 85 | +37% | +15% | +13% |
| APP | Communication Services | Base | 94 | 99 | 93 | 87 | 94 | 100 | 51 | +46% | +89% | +128% |
| NVDA | Technology | Exit | 94 | 99 | 98 | 82 | 86 | 91 | 75 | +93% | +75% | +69% |
| MU | Technology | Exit | 93 | 100 | 100 | 77 | 97 | 96 | 72 | +333% | +85% | +91% |
| CRWD | Technology | Confirmed trend * | 93 | 85 | 83 | 93 | 80 | 5 | 54 | +26% | +75% | -3% |
| IOT | Technology | Confirmed trend * | 93 | 78 | 86 | 89 | 62 | 14 | 98 | +30% | +77% | +3% |
| CRDO | Technology | Exit | 92 | 73 | 98 | 77 | 63 | 58 | 38 | +134% | +66% | +18% |
| INSM | Healthcare | Base | 92 | 61 | 99 | 76 | 71 | 2 | 19 | +240% | +84% | -40% |
| DELL | Technology | Exit | 92 | 51 | 93 | 81 | 33 | 90 | 99 | +72% | +20% | +65% |
| DDOG | Technology | Exit | 92 | 82 | 87 | 87 | 69 | 10 | 92 | +33% | +80% | +1% |
| SNDK | Technology | Exit | 91 | 100 | 99 | 74 | 96 | 100 | 90 | +272% | +80% | +126% |
| RDDT | Communication Services | Exit | 91 | 98 | 95 | 78 | 84 | 90 | 90 | +62% | +92% | +32% |
| BE | Industrials | Exit | 91 | 75 | 97 | 76 | 49 | 73 | 99 | +111% | +32% | +20% |

**50/50/0/0/0/0** — top decile of the 50/50/0/0/0/0 blend → 39; in a buy state: 5

| Ticker | Sector | State | Growth pct | Quality pct | Level | Durability | Profitability | ROIC | Earn. quality | Rev growth TTM | Gross margin | ROIC (raw) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ALAB | Technology | Exit | 100 | 85 | 99 | 100 | 64 | 54 | 87 | +115% | +74% | +18% |
| CRWV | Technology | Exit | 100 | 1 | 98 | 100 | 18 | 6 | 5 | +130% | +67% | -0% |
| AVGO | Technology | Caution | 99 | 90 | 96 | 98 | 77 | 77 | 15 | +67% | +69% | +31% |
| RKLB | Industrials | Exit | 99 | 36 | 96 | 97 | 59 | 1 | 11 | +59% | +36% | -13% |
| APH | Technology | Caution | 99 | 82 | 95 | 97 | 58 | 70 | 83 | +58% | +39% | +24% |
| PLTR | Technology | Confirmed trend * | 99 | 99 | 97 | 94 | 94 | 80 | 84 | +87% | +85% | +34% |
| ANET | Technology | Confirmed trend * | 98 | 79 | 92 | 99 | 55 | 76 | 84 | +41% | +63% | +29% |
| MPWR | Technology | Caution | 98 | 67 | 92 | 98 | 54 | 75 | 50 | +40% | +55% | +27% |
| STX | Technology | Exit | 98 | 97 | 92 | 98 | 80 | 97 | 67 | +44% | +50% | +95% |
| LITE | Technology | Exit | 98 | 76 | 96 | 93 | 65 | 44 | 51 | +103% | +46% | +14% |
| VRT | Industrials | Exit | 97 | 93 | 90 | 99 | 71 | 94 | 59 | +35% | +38% | +40% |
| 2330.TW | Technology | Exit | 97 | 96 | 90 | 98 | 82 | 86 | 31 | +36% | +66% | +51% |
| FTAI | Industrials | Exit | 97 | 3 | 93 | 95 | 11 | 67 | 6 | +46% | +31% | +19% |
| FIX | Industrials | Exit | 97 | 91 | 94 | 94 | 60 | 100 | 92 | +51% | +26% | +107% |
| MRVL | Technology | Exit | 96 | 45 | 88 | 98 | 60 | 23 | 10 | +35% | +53% | +7% |
| SNOW | Technology | Caution | 96 | 64 | 89 | 97 | 64 | 1 | 67 | +36% | +67% | -27% |
| LRCX | Technology | Exit | 96 | 87 | 86 | 99 | 67 | 94 | 36 | +33% | +51% | +75% |
| AFRM | Financial Services | Caution | 96 | 90 | 88 | 98 | 75 | 10 | 98 | +30% | +71% | +4% |
| SOFI | Financial Services | Exit | 95 | 58 | 90 | 94 | 57 | 14 | 72 | +38% | +77% | +6% |
| SMCI | Technology | Exit | 95 | 46 | 99 | 84 | 38 | 64 | 79 | +156% | +12% | +21% |
| COHR | Technology | Exit | 95 | 30 | 85 | 99 | 42 | 19 | 59 | +31% | +38% | +6% |
| NET | Technology | Confirmed trend * | 95 | 16 | 88 | 94 | 32 | 2 | 69 | +36% | +72% | -7% |
| PWR | Industrials | Caution | 94 | 40 | 90 | 92 | 39 | 44 | 85 | +37% | +15% | +13% |
| APP | Communication Services | Base | 94 | 99 | 93 | 87 | 94 | 100 | 51 | +46% | +89% | +128% |
| NVDA | Technology | Exit | 94 | 99 | 98 | 82 | 86 | 91 | 75 | +93% | +75% | +69% |
| MU | Technology | Exit | 93 | 100 | 100 | 77 | 97 | 96 | 72 | +333% | +85% | +91% |
| CRWD | Technology | Confirmed trend * | 93 | 85 | 83 | 93 | 80 | 5 | 54 | +26% | +75% | -3% |
| GRAB | Technology | Exit | 93 | 27 | 81 | 95 | 45 | 16 |  | +23% | +44% | +4% |
| IOT | Technology | Confirmed trend * | 93 | 78 | 86 | 89 | 62 | 14 | 98 | +30% | +77% | +3% |
| CRDO | Technology | Exit | 92 | 73 | 98 | 77 | 63 | 58 | 38 | +134% | +66% | +18% |
| INSM | Healthcare | Base | 92 | 61 | 99 | 76 | 71 | 2 | 19 | +240% | +84% | -40% |
| DELL | Technology | Exit | 92 | 51 | 93 | 81 | 33 | 90 | 99 | +72% | +20% | +65% |
| DDOG | Technology | Exit | 92 | 82 | 87 | 87 | 69 | 10 | 92 | +33% | +80% | +1% |
| SNDK | Technology | Exit | 91 | 100 | 99 | 74 | 96 | 100 | 90 | +272% | +80% | +126% |
| RDDT | Communication Services | Exit | 91 | 98 | 95 | 78 | 84 | 90 | 90 | +62% | +92% | +32% |
| MELI | Consumer Cyclical | Exit | 91 | 24 | 93 | 80 | 42 | 46 | 15 | +47% | +42% | +13% |
| BE | Industrials | Exit | 91 | 75 | 97 | 76 | 49 | 73 | 99 | +111% | +32% | +20% |
| HPE | Technology | Exit | 90 | 62 | 86 | 86 | 58 | 30 | 63 | +36% | +38% | +9% |
| ISRG | Healthcare | Base | 90 | 80 | 77 | 94 | 56 | 70 | 86 | +20% | +67% | +20% |

**20/15/15/10/15/10** — top decile of the 20/15/15/10/15/10 blend → 39; in a buy state: 8

| Ticker | Sector | State | Growth pct | Quality pct | Level | Durability | Profitability | ROIC | Earn. quality | Rev growth TTM | Gross margin | ROIC (raw) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| ALAB | Technology | Exit | 100 | 85 | 99 | 100 | 64 | 54 | 87 | +115% | +74% | +18% |
| AVGO | Technology | Caution | 99 | 90 | 96 | 98 | 77 | 77 | 15 | +67% | +69% | +31% |
| APH | Technology | Caution | 99 | 82 | 95 | 97 | 58 | 70 | 83 | +58% | +39% | +24% |
| PLTR | Technology | Confirmed trend * | 99 | 99 | 97 | 94 | 94 | 80 | 84 | +87% | +85% | +34% |
| ANET | Technology | Confirmed trend * | 98 | 79 | 92 | 99 | 55 | 76 | 84 | +41% | +63% | +29% |
| MPWR | Technology | Caution | 98 | 67 | 92 | 98 | 54 | 75 | 50 | +40% | +55% | +27% |
| STX | Technology | Exit | 98 | 97 | 92 | 98 | 80 | 97 | 67 | +44% | +50% | +95% |
| VRT | Industrials | Exit | 97 | 93 | 90 | 99 | 71 | 94 | 59 | +35% | +38% | +40% |
| 2330.TW | Technology | Exit | 97 | 96 | 90 | 98 | 82 | 86 | 31 | +36% | +66% | +51% |
| FIX | Industrials | Exit | 97 | 91 | 94 | 94 | 60 | 100 | 92 | +51% | +26% | +107% |
| LRCX | Technology | Exit | 96 | 87 | 86 | 99 | 67 | 94 | 36 | +33% | +51% | +75% |
| AFRM | Financial Services | Caution | 96 | 90 | 88 | 98 | 75 | 10 | 98 | +30% | +71% | +4% |
| SMCI | Technology | Exit | 95 | 46 | 99 | 84 | 38 | 64 | 79 | +156% | +12% | +21% |
| APP | Communication Services | Base | 94 | 99 | 93 | 87 | 94 | 100 | 51 | +46% | +89% | +128% |
| NVDA | Technology | Exit | 94 | 99 | 98 | 82 | 86 | 91 | 75 | +93% | +75% | +69% |
| MU | Technology | Exit | 93 | 100 | 100 | 77 | 97 | 96 | 72 | +333% | +85% | +91% |
| IOT | Technology | Confirmed trend * | 93 | 78 | 86 | 89 | 62 | 14 | 98 | +30% | +77% | +3% |
| DELL | Technology | Exit | 92 | 51 | 93 | 81 | 33 | 90 | 99 | +72% | +20% | +65% |
| SNDK | Technology | Exit | 91 | 100 | 99 | 74 | 96 | 100 | 90 | +272% | +80% | +126% |
| RDDT | Communication Services | Exit | 91 | 98 | 95 | 78 | 84 | 90 | 90 | +62% | +92% | +32% |
| BE | Industrials | Exit | 91 | 75 | 97 | 76 | 49 | 73 | 99 | +111% | +32% | +20% |
| ISRG | Healthcare | Base | 90 | 80 | 77 | 94 | 56 | 70 | 86 | +20% | +67% | +20% |
| LLY | Healthcare | Confirmed trend * | 88 | 97 | 91 | 78 | 69 | 93 | 97 | +46% | +84% | +37% |
| WDC | Technology | Exit | 88 | 97 | 79 | 88 | 80 | 87 | 75 | +43% | +53% | +51% |
| P | Technology | Confirmed trend * | 87 | 65 | 87 | 79 | 48 | 62 | 87 | +37% | +69% | +20% |
| EME | Industrials | Exit | 87 | 54 | 80 | 84 | 35 | 93 | 91 | +22% | +20% | +39% |
| FICO | Technology | Exit | 86 | 98 | 81 | 79 | 88 | 95 | 41 | +27% | +86% | +84% |
| TEAM | Technology | Exit | 83 | 98 | 81 | 74 | 85 | 67 | 84 | +27% | +86% | +23% |
| ADSK | Technology | Exit | 82 | 95 | 70 | 83 | 79 | 72 | 50 | +18% | +91% | +24% |
| SN | Consumer Cyclical | Confirmed trend * | 81 | 87 | 77 | 73 | 64 | 68 | 79 | +19% | +51% | +25% |
| KEYS | Technology | Exit | 80 | 96 | 77 | 70 | 77 | 63 | 76 | +33% | +66% | +20% |
| HWM | Industrials | Caution | 79 | 95 | 78 | 64 | 73 | 78 | 77 | +22% | +37% | +23% |
| TER | Technology | Exit | 77 | 92 | 92 | 47 | 66 | 83 | 90 | +75% | +59% | +38% |
| GEV | Industrials | Exit | 77 | 92 | 74 | 64 | 65 | 99 | 76 | +17% | +22% | +100% |
| EXPD | Industrials | Confirmed trend * | 76 | 75 | 70 | 66 | 48 | 96 | 83 | +19% | +27% | +58% |
| REGN | Healthcare | Confirmed trend * | 76 | 90 | 71 | 64 | 71 | 49 | 84 | +19% | +86% | +12% |
| FTNT | Technology | Caution | 72 | 93 | 74 | 54 | 66 | 99 | 76 | +20% | +80% | +100% |
| TPR | Consumer Cyclical | Caution | 60 | 99 | 54 | 49 | 86 | 91 | 82 | +14% | +78% | +40% |
| EXPE | Consumer Cyclical | Exit | 51 | 98 | 57 | 33 | 77 | 96 | 86 | +13% | +90% | +96% |

**Overlap between the rules (names in both):**

| | G10.Q75 | G15.Q75.G67 | G15.Q75.G50 | G20.Q75.G50 | 50/50/0/0/0/0 | 20/15/15/10/15/10 |
|---|---:|---:|---:|---:|---:|---:|
| G10.Q75 | 30 | 27 | 20 | 28 | 30 | 22 |
| G15.Q75.G67 | 27 | 30 | 23 | 29 | 30 | 20 |
| G15.Q75.G50 | 20 | 23 | 23 | 22 | 23 | 16 |
| G20.Q75.G50 | 28 | 29 | 22 | 30 | 30 | 21 |
| 50/50/0/0/0/0 | 30 | 30 | 23 | 30 | 39 | 22 |
| 20/15/15/10/15/10 | 22 | 20 | 16 | 21 | 22 | 39 |

Only in G10.Q75: BE, HPE, ISRG  
Only in G15.Q75.G67: MRVL, PWR, RKLB

Only in G15.Q75.G67: CRDO, DDOG, DELL, INSM, IOT, RDDT, SNDK  
Only in G15.Q75.G50: —

## M. Legend study — what distinguished the decade-long compounders at the time

Rows (scored core name × month-end with a 3-year forward window): 60,382; 'legend window' = forward 3-year CAGR ≥ 25%: 26.0% of rows; ≥ 35%: 12.0%.

**Which signals, measured at the time, foretold a legend window (all scored names):**

| Feature | Spearman vs fwd 3y CAGR | Legend rate, top quintile | bottom quintile | Lift | Median legends | Median rest |
|---|---:|---:|---:|---:|---:|---:|
| sue4 | +0.094 | 33% | 26% | 1.27 | 0.0619 | 0.048 |
| g_q | -0.058 | 33% | 25% | 1.26 | 0.0863 | 0.0678 |
| g_3y_vs_sector | -0.062 | 32% | 25% | 1.26 | 0.00641 | -0.000452 |
| g_ttm_vs_sector | -0.115 | 34% | 25% | 1.26 | 0.00884 | -0.00113 |
| g_ttm | -0.117 | 34% | 25% | 1.26 | 0.0849 | 0.0668 |
| g_3y | -0.055 | 32% | 25% | 1.25 | 0.0768 | 0.0679 |
| growth_durability | -0.135 | 33% | 24% | 1.25 | 45.2 | 41.4 |
| growth_level | -0.066 | 33% | 23% | 1.24 | 53 | 47.5 |
| earnings_quality | +0.133 | 31% | 23% | 1.21 | 50.5 | 43.1 |
| ev_sales | +0.062 | 31% | 29% | 1.20 | 2.26 | 2.3 |
| ret504 | +0.054 | 31% | 29% | 1.20 | 0.213 | 0.239 |
| ret504_pct | +0.123 | 31% | 29% | 1.20 | 0.514 | 0.498 |
| gp_growth | -0.075 | 31% | 25% | 1.18 | 0.0909 | 0.071 |
| ret504_vs_sector | +0.119 | 30% | 29% | 1.18 | 0.000961 | 0 |
| cash_conv | +0.057 | 29% | 25% | 1.16 | 1.09 | 1.05 |
| dual4 | +0.210 | 30% | 22% | 1.15 | 0.5 | 0.25 |
| mom12_1 | +0.064 | 30% | 29% | 1.15 | 0.115 | 0.139 |
| mom12_1_vs_sector | +0.097 | 30% | 29% | 1.15 | 0 | 0 |
| rs63 | -0.014 | 29% | 30% | 1.10 | 0.0135 | 0.0154 |
| balance_sheet | -0.162 | 28% | 30% | 1.09 | 51.5 | 52.3 |
| accel | +0.048 | 28% | 30% | 1.08 | -0.00617 | -0.00203 |
| gm_ttm | +0.012 | 28% | 27% | 1.07 | 0.433 | 0.42 |
| gm_ttm_vs_sector | -0.023 | 28% | 28% | 1.07 | 0 | 0 |
| pt_rev_90 | +nan | 22% | 27% | 1.00 | -0.0294 | -0.0179 |
| profitability | -0.208 | 26% | 27% | 0.99 | 50.1 | 51 |
| roic_vs_sector | -0.007 | 25% | 31% | 0.98 | -0.000868 | 0 |
| roic | -0.040 | 25% | 32% | 0.98 | 0.138 | 0.143 |
| grade_breadth_90 | +0.047 | 23% | 23% | 0.97 | 0 | 0 |
| returns_on_capital | +0.074 | 24% | 31% | 0.93 | 50 | 52.1 |
| dd252 | +0.206 | 22% | 33% | 0.86 | -0.114 | -0.0788 |
| size_log_rev | +0.053 | 21% | 39% | 0.81 | 9.77 | 10 |

**Trimming the relative-strength candidates** (14,963 rows; legend rate 30%, median forward 3y CAGR 16.6%, median forward 3y max drawdown -29%). Conditions = feature in the top half / top quarter within the date among candidates; the best single and paired conditions by median forward CAGR, requiring ≥ 8% of candidate rows:

| Rule (among RS candidates) | Share of candidates | Legend rate | Median fwd 3y CAGR | Median fwd 5y CAGR | Median fwd 3y max DD |
|---|---:|---:|---:|---:|---:|
| size_log_rev bottom half | 50% | 36% | +18.2% | +17.8% | -31% |
| cash_conv top quarter | 23% | 34% | +18.1% | +17.1% | -29% |
| cash_conv top half | 46% | 32% | +17.7% | +16.8% | -27% |
| mom12_1_vs_sector top quarter | 26% | 34% | +17.3% | +16.8% | -34% |
| sue4 top quarter | 24% | 34% | +17.3% | +16.1% | -33% |
| balance_sheet top quarter | 26% | 30% | +17.3% | +16.7% | -27% |
| sue4 top half | 47% | 32% | +17.3% | +16.1% | -31% |
| earnings_quality top quarter | 24% | 32% | +17.2% | +16.2% | -31% |
| gm_ttm_vs_sector top half | 51% | 32% | +17.2% | +16.8% | -28% |
| ret504_vs_sector top quarter | 26% | 34% | +17.2% | +16.2% | -36% |
| ret504_pct top quarter | 26% | 34% | +17.2% | +16.2% | -37% |
| ret504 top quarter | 26% | 34% | +17.2% | +16.2% | -37% |
| cash_conv top quarter & sue4 top quarter | 7% | 43% | +22.0% | +19.4% | -32% |
| cash_conv top quarter & earnings_quality top quarter | 6% | 42% | +21.1% | +18.7% | -29% |
| size_log_rev bottom half & balance_sheet top quarter | 9% | 40% | +20.6% | +18.7% | -29% |
| cash_conv top quarter & ret504_vs_sector top quarter | 6% | 40% | +20.6% | +18.0% | -33% |
| cash_conv top quarter & mom12_1_vs_sector top quarter | 6% | 39% | +20.5% | +18.9% | -32% |
| cash_conv top quarter & sue4 top half | 12% | 40% | +20.1% | +18.3% | -31% |
| cash_conv top half & sue4 top quarter | 11% | 38% | +20.1% | +18.4% | -31% |
| cash_conv top quarter & ret504 top quarter | 6% | 39% | +20.0% | +18.1% | -33% |
| cash_conv top quarter & ret504_pct top quarter | 6% | 39% | +20.0% | +18.1% | -33% |
| size_log_rev bottom half & sue4 top quarter | 14% | 40% | +19.9% | +17.2% | -33% |

**The realised legends** — each name's best 5-year window (CAGR) and what the panel saw at its start (blank = not scored then):

| Ticker | Window start | 5y CAGR | Rev growth TTM | 3y CAGR | vs sector | Gross margin | vs sector | ROIC | Dual beats | 2y return pct | log10 revenue |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NST.AX | 2009-02-27 | 157% |  |  |  |  |  |  |  |  |  |
| 0027.HK | 2008-10-31 | 153% |  |  |  |  |  |  |  |  |  |
| PRIO3.SA | 2016-01-31 | 149% |  |  |  |  |  |  |  |  |  |
| 5803.T | 2020-10-30 | 144% |  |  |  |  |  |  |  |  |  |
| 6920.T | 2016-06-30 | 136% |  |  |  |  |  |  |  |  |  |
| BSE.NS | 2020-05-31 | 134% |  |  |  |  |  |  |  |  |  |
| 267260.KS | 2020-06-30 | 132% |  |  |  |  |  |  |  |  |  |
| 6223.TWO | 2021-05-31 | 129% |  |  |  |  |  |  |  |  |  |
| 2333.HK | 2008-11-30 | 128% |  |  |  |  |  |  |  |  |  |
| CLS.TO | 2020-10-30 | 128% |  |  |  |  |  |  |  |  |  |
| GVT&D.NS | 2007-12-31 | 127% |  |  |  |  |  |  |  |  |  |
| 298040.KS | 2021-04-30 | 125% |  |  |  |  |  |  |  |  |  |
| ASELS.IS | 2021-04-30 | 125% |  |  |  |  |  |  |  |  |  |
| ADANIENT.NS | 2017-09-29 | 123% |  |  |  |  |  |  |  |  |  |
| 3017.TW | 2021-08-31 | 122% |  |  |  |  |  |  |  |  |  |
| 3661.TW | 2019-01-31 | 121% |  |  |  |  |  |  |  |  |  |
| AMD | 2015-08-31 | 119% | -21% | -10% | -29% | 30% | -17% | -33% | 0% | 0% | 9.67 |
| 042700.KS | 2019-05-31 | 118% |  |  |  |  |  |  |  |  |  |
| SMCI | 2019-03-31 | 117% | 44% | 22% | 32% | 13% | -41% | 9% |  | 3% | 9.53 |
| ADANIENSOL.NS | 2016-05-31 | 115% |  |  |  |  |  |  |  |  |  |
| SHOP.TO | 2016-06-30 | 115% |  |  |  |  |  |  |  |  |  |
| 1519.TW | 2019-04-30 | 114% |  |  |  |  |  |  |  |  |  |
| ADANIGREEN.NS | 2019-04-30 | 114% |  |  |  |  |  |  |  |  |  |
| GMAB.CO | 2011-11-30 | 114% |  |  |  |  |  |  |  |  |  |
| TUPRS.IS | 2021-08-31 | 112% |  |  |  |  |  |  |  |  |  |

Medians at the window start — legends (5y CAGR ≥ 30%, n=1104) vs the rest (n=88): g_ttm: 0.0618 vs 0.0502; g_3y: 0.0566 vs 0.0314; g_ttm_vs_sector: -0.00427 vs -0.0134; gm_ttm: 0.401 vs 0.422; gm_ttm_vs_sector: -0.0149 vs 0.0216; roic: 0.122 vs 0.141; dual4: 0.5 vs 0.25; ret504_pct: 0.268 vs 0.278; size_log_rev: 9.72 vs 10.1

## G. All-weather test — what each weight mix held going into a crash, how far it fell, and who came back

Crash = NASDAQ-100 close 18%+ below its 2-year high (from the storm-warning regime file); peak = the last high before the trough. 'Holdings at the peak' = the names in the top decile of that weight mix at the last month-end before the peak (any state). Their fall = buy-and-hold from that month-end to the first month-end after the trough (no breaker, no exits: the stocks themselves). 'Back within 12M' = the share of those names whose price, at some month-end within 12 months of the trough, was back above the pre-crash level. '12M from trough' = their buy-and-hold return over the 12 months after the trough month-end. Portfolio rows = the event-driven rule with the breaker over the same 12 months.

**The stocks each mix held at the peak:**

| Episode | Weights | Names held | Median fall | Worst quartile fall | Back within 12M | Median 12M from trough | Mean 12M from trough | Positive 12M | Beat S&P 12M | S&P fall | S&P 12M |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Oct 2007 → Nov 2008 (-54%) | 20/15/15/10/15/10 | 24 | -41.7% | -51.8% | 42% | +41.7% | +59.3% | 100% | 88% | -39.0% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | 50/50/0/0/0/0 | 3 | -26.9% | -42.0% | 0% | +31.1% | +26.2% | 100% | 67% | -39.0% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | 30/30/25/5/5/0 | 24 | -29.0% | -47.2% | 33% | +41.7% | +51.0% | 100% | 83% | -39.0% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | 30/30/20/10/10/0 | 24 | -30.7% | -55.5% | 33% | +41.4% | +51.5% | 100% | 79% | -39.0% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | 35/35/25/2.5/2.5/0 | 24 | -27.7% | -41.5% | 38% | +41.4% | +50.4% | 100% | 79% | -39.0% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | 22/35/24/6/7/6 | 24 | -32.7% | -51.8% | 42% | +44.6% | +55.6% | 100% | 88% | -39.0% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | 0/0/33/33/0/33 | 24 | -30.7% | -45.9% | 50% | +39.8% | +48.9% | 100% | 75% | -39.0% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | G20.Q50 | 3 | -55.5% | -56.3% | 0% | +99.0% | +81.0% | 100% | 100% | -39.0% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | G15.Q50 | 2 | -42.0% | -49.6% | 0% | +23.8% | +23.8% | 100% | 50% | -39.0% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | G10.Q50 | 2 | -42.0% | -49.6% | 0% | +23.8% | +23.8% | 100% | 50% | -39.0% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | G20.Q33 | 2 | -55.5% | -55.5% | 0% | +99.0% | +99.0% | 100% | 100% | -39.0% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | G20+Q50 | 4 | -55.5% | -55.9% | 0% | +72.0% | +61.4% | 100% | 75% | -39.0% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | Q30.G33 | 2 | -42.0% | -49.6% | 0% | +23.8% | +23.8% | 100% | 50% | -39.0% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | G20 | 5 | -55.5% | -55.5% | 0% | +45.1% | +55.3% | 100% | 80% | -39.0% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | G20.Q50.G50 | 3 | -55.5% | -56.3% | 0% | +99.0% | +81.0% | 100% | 100% | -39.0% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | G25.Q50.G50 | 2 | -42.0% | -49.6% | 0% | +23.8% | +23.8% | 100% | 50% | -39.0% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | G20.Q50.B50 | 2 | -55.5% | -55.5% | 0% | +99.0% | +99.0% | 100% | 100% | -39.0% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | G10.Q75 | 3 | -26.9% | -42.0% | 0% | +31.1% | +26.2% | 100% | 67% | -39.0% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | G10.Q67 | 3 | -26.9% | -42.0% | 0% | +31.1% | +26.2% | 100% | 67% | -39.0% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | G15.Q75 | 3 | -26.9% | -42.0% | 0% | +31.1% | +26.2% | 100% | 67% | -39.0% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | G15.Q67 | 3 | -26.9% | -42.0% | 0% | +31.1% | +26.2% | 100% | 67% | -39.0% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | G20.Q75.G50 | 2 | -42.0% | -49.6% | 0% | +23.8% | +23.8% | 100% | 50% | -39.0% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | G15.Q75.G67 | 3 | -26.9% | -42.0% | 0% | +31.1% | +26.2% | 100% | 67% | -39.0% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | G15.Q75.G50 | 2 | -25.0% | -26.0% | 0% | +16.8% | +16.8% | 100% | 50% | -39.0% | +22.2% |
| Aug 2018 → Dec 2018 (-23%) | 20/15/15/10/15/10 | 33 | -3.3% | -11.8% | 97% | +43.3% | +50.5% | 97% | 67% | -11.0% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | 50/50/0/0/0/0 | 33 | -2.6% | -13.6% | 97% | +37.3% | +48.0% | 97% | 61% | -11.0% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | 30/30/25/5/5/0 | 33 | +0.6% | -13.2% | 97% | +41.3% | +50.1% | 97% | 67% | -11.0% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | 30/30/20/10/10/0 | 33 | +0.6% | -9.8% | 97% | +41.3% | +48.2% | 97% | 64% | -11.0% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | 35/35/25/2.5/2.5/0 | 33 | +1.3% | -9.7% | 97% | +37.3% | +49.3% | 97% | 64% | -11.0% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | 22/35/24/6/7/6 | 33 | +0.6% | -9.8% | 97% | +37.3% | +47.8% | 97% | 61% | -11.0% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | 0/0/33/33/0/33 | 33 | -3.5% | -9.7% | 85% | +29.9% | +34.1% | 91% | 58% | -11.0% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | G20.Q50 | 34 | -3.8% | -13.6% | 97% | +46.9% | +50.9% | 97% | 68% | -11.0% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | G15.Q50 | 26 | +2.6% | -9.8% | 96% | +48.7% | +50.9% | 96% | 69% | -11.0% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | G10.Q50 | 17 | +8.4% | -4.1% | 94% | +45.8% | +43.6% | 94% | 65% | -11.0% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | G20.Q33 | 22 | -4.5% | -13.6% | 95% | +49.8% | +52.3% | 95% | 64% | -11.0% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | G20+Q50 | 33 | -3.4% | -13.2% | 97% | +45.8% | +49.5% | 97% | 67% | -11.0% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | Q30.G33 | 33 | -3.4% | -11.8% | 97% | +48.0% | +51.4% | 97% | 70% | -11.0% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | G20 | 66 | -3.4% | -12.8% | 94% | +41.4% | +48.1% | 97% | 61% | -11.0% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | G20.Q50.G50 | 18 | +8.7% | -4.0% | 94% | +48.7% | +44.0% | 94% | 67% | -11.0% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | G25.Q50.G50 | 22 | +4.8% | -8.6% | 95% | +48.7% | +46.2% | 95% | 68% | -11.0% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | G20.Q50.B50 | 18 | -1.0% | -9.8% | 94% | +55.7% | +51.5% | 94% | 67% | -11.0% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | G10.Q75 | 25 | +1.3% | -8.3% | 96% | +32.1% | +39.4% | 96% | 56% | -11.0% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | G10.Q67 | 23 | +1.3% | -6.2% | 96% | +29.1% | +38.2% | 96% | 52% | -11.0% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | G15.Q75 | 38 | -0.5% | -9.3% | 97% | +36.3% | +47.5% | 97% | 61% | -11.0% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | G15.Q67 | 34 | +0.9% | -8.3% | 97% | +33.7% | +44.6% | 97% | 59% | -11.0% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | G20.Q75.G50 | 26 | +0.9% | -8.3% | 96% | +33.7% | +44.8% | 96% | 58% | -11.0% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | G15.Q75.G67 | 26 | +0.9% | -8.3% | 96% | +33.7% | +44.8% | 96% | 58% | -11.0% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | G15.Q75.G50 | 19 | +1.3% | -8.9% | 95% | +37.3% | +47.9% | 95% | 63% | -11.0% | +28.9% |
| Feb 2020 → Mar 2020 (-28%) | 20/15/15/10/15/10 | 35 | -2.9% | -11.6% | 100% | +71.4% | +82.4% | 97% | 69% | -19.9% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | 50/50/0/0/0/0 | 35 | +1.1% | -6.0% | 100% | +80.3% | +124.8% | 100% | 74% | -19.9% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | 30/30/25/5/5/0 | 35 | +3.9% | -6.3% | 100% | +74.5% | +100.7% | 97% | 71% | -19.9% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | 30/30/20/10/10/0 | 35 | +1.1% | -7.7% | 100% | +68.8% | +95.2% | 97% | 66% | -19.9% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | 35/35/25/2.5/2.5/0 | 35 | +1.1% | -10.0% | 100% | +76.6% | +106.4% | 97% | 71% | -19.9% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | 22/35/24/6/7/6 | 35 | +1.4% | -7.7% | 100% | +68.8% | +92.9% | 97% | 66% | -19.9% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | 0/0/33/33/0/33 | 35 | -6.4% | -13.1% | 100% | +61.9% | +57.7% | 97% | 63% | -19.9% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | G20.Q50 | 35 | -3.6% | -12.5% | 97% | +68.8% | +92.8% | 97% | 69% | -19.9% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | G15.Q50 | 27 | -1.8% | -11.6% | 100% | +74.5% | +93.0% | 96% | 70% | -19.9% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | G10.Q50 | 18 | -0.2% | -6.5% | 100% | +77.5% | +99.6% | 100% | 78% | -19.9% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | G20.Q33 | 23 | -6.0% | -12.5% | 100% | +68.8% | +86.3% | 96% | 70% | -19.9% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | G20+Q50 | 30 | -2.7% | -12.2% | 100% | +68.3% | +89.3% | 97% | 70% | -19.9% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | Q30.G33 | 34 | -10.1% | -16.1% | 97% | +58.2% | +67.7% | 97% | 59% | -19.9% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | G20 | 69 | -3.6% | -12.3% | 96% | +77.5% | +102.6% | 99% | 68% | -19.9% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | G20.Q50.G50 | 18 | +2.7% | -6.5% | 100% | +77.7% | +118.9% | 100% | 78% | -19.9% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | G25.Q50.G50 | 23 | +0.7% | -6.3% | 100% | +77.5% | +107.4% | 100% | 74% | -19.9% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | G20.Q50.B50 | 18 | -3.4% | -10.0% | 100% | +76.0% | +105.1% | 94% | 72% | -19.9% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | G10.Q75 | 27 | +1.4% | -6.0% | 100% | +77.5% | +107.7% | 100% | 74% | -19.9% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | G10.Q67 | 24 | +1.0% | -6.2% | 100% | +77.5% | +110.5% | 100% | 75% | -19.9% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | G15.Q75 | 40 | +0.9% | -11.4% | 98% | +77.0% | +103.6% | 98% | 70% | -19.9% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | G15.Q67 | 35 | +1.4% | -10.0% | 100% | +76.6% | +102.5% | 97% | 71% | -19.9% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | G20.Q75.G50 | 27 | +3.9% | -6.0% | 100% | +77.9% | +115.2% | 100% | 74% | -19.9% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | G15.Q75.G67 | 27 | +3.9% | -6.0% | 100% | +77.9% | +115.2% | 100% | 74% | -19.9% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | G15.Q75.G50 | 21 | +4.5% | -6.0% | 100% | +80.3% | +129.9% | 100% | 76% | -19.9% | +53.7% |
| Nov 2021 → Dec 2022 (-36%) | 20/15/15/10/15/10 | 37 | -22.2% | -37.5% | 62% | +58.3% | +61.7% | 92% | 73% | -16.6% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | 50/50/0/0/0/0 | 37 | -46.2% | -67.9% | 41% | +65.1% | +78.5% | 89% | 73% | -16.6% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | 30/30/25/5/5/0 | 37 | -32.6% | -55.2% | 49% | +61.4% | +75.0% | 95% | 81% | -16.6% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | 30/30/20/10/10/0 | 37 | -33.2% | -54.0% | 51% | +65.0% | +77.7% | 97% | 84% | -16.6% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | 35/35/25/2.5/2.5/0 | 37 | -34.8% | -61.1% | 49% | +65.1% | +77.0% | 95% | 81% | -16.6% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | 22/35/24/6/7/6 | 37 | -27.9% | -44.0% | 54% | +61.4% | +72.2% | 95% | 81% | -16.6% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | 0/0/33/33/0/33 | 37 | -2.1% | -20.1% | 68% | +28.7% | +38.7% | 92% | 54% | -16.6% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | G20.Q50 | 37 | -27.5% | -44.0% | 49% | +58.3% | +60.9% | 89% | 76% | -16.6% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | G15.Q50 | 28 | -29.4% | -53.5% | 54% | +63.2% | +65.4% | 89% | 71% | -16.6% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | G10.Q50 | 19 | -31.3% | -58.2% | 58% | +79.4% | +74.2% | 95% | 68% | -16.6% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | G20.Q33 | 25 | -26.1% | -38.0% | 52% | +56.0% | +63.3% | 92% | 72% | -16.6% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | G20+Q50 | 45 | -26.1% | -43.1% | 47% | +56.0% | +56.8% | 89% | 71% | -16.6% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | Q30.G33 | 36 | -24.8% | -37.6% | 53% | +53.0% | +58.8% | 92% | 75% | -16.6% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | G20 | 73 | -31.3% | -55.2% | 40% | +56.0% | +62.1% | 85% | 73% | -16.6% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | G20.Q50.G50 | 19 | -37.5% | -58.2% | 53% | +65.0% | +75.3% | 95% | 74% | -16.6% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | G25.Q50.G50 | 24 | -32.4% | -56.1% | 58% | +63.2% | +70.2% | 92% | 75% | -16.6% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | G20.Q50.B50 | 19 | -32.6% | -58.2% | 58% | +58.8% | +73.2% | 95% | 74% | -16.6% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | G10.Q75 | 28 | -36.1% | -63.0% | 54% | +80.9% | +84.1% | 93% | 75% | -16.6% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | G10.Q67 | 25 | -34.8% | -62.4% | 56% | +82.0% | +89.0% | 96% | 76% | -16.6% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | G15.Q75 | 42 | -29.4% | -59.3% | 55% | +79.5% | +75.0% | 88% | 76% | -16.6% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | G15.Q67 | 37 | -31.3% | -54.0% | 54% | +79.5% | +78.2% | 92% | 78% | -16.6% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | G20.Q75.G50 | 28 | -33.0% | -61.4% | 57% | +79.6% | +85.6% | 96% | 79% | -16.6% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | G15.Q75.G67 | 29 | -31.3% | -62.4% | 55% | +79.8% | +82.7% | 93% | 76% | -16.6% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | G15.Q75.G50 | 22 | -40.7% | -68.6% | 50% | +83.1% | +78.8% | 91% | 68% | -16.6% | +24.2% |
| Feb 2025 → Apr 2025 (-23%) | 20/15/15/10/15/10 | 38 | -4.3% | -12.1% | 92% | +21.0% | +47.3% | 66% | 42% | -7.8% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | 50/50/0/0/0/0 | 38 | -4.3% | -15.2% | 84% | +10.7% | +28.9% | 53% | 37% | -7.8% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | 30/30/25/5/5/0 | 38 | -3.7% | -13.0% | 87% | -0.2% | +26.9% | 50% | 29% | -7.8% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | 30/30/20/10/10/0 | 38 | -3.8% | -13.0% | 89% | +13.5% | +31.0% | 55% | 32% | -7.8% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | 35/35/25/2.5/2.5/0 | 38 | -2.0% | -13.0% | 87% | -4.8% | +23.7% | 47% | 26% | -7.8% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | 22/35/24/6/7/6 | 38 | -3.8% | -10.8% | 87% | +7.9% | +28.8% | 53% | 29% | -7.8% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | 0/0/33/33/0/33 | 38 | -0.8% | -8.4% | 89% | +21.5% | +48.0% | 68% | 39% | -7.8% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | G20.Q50 | 38 | -2.5% | -10.1% | 89% | +4.3% | +34.1% | 53% | 29% | -7.8% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | G15.Q50 | 29 | -3.3% | -10.8% | 86% | -4.2% | +29.0% | 48% | 28% | -7.8% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | G10.Q50 | 20 | -2.0% | -14.7% | 80% | -4.8% | +23.5% | 45% | 25% | -7.8% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | G20.Q33 | 25 | -1.7% | -10.6% | 92% | +3.9% | +26.4% | 52% | 24% | -7.8% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | G20+Q50 | 48 | -3.5% | -10.6% | 90% | +7.7% | +31.5% | 54% | 29% | -7.8% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | Q30.G33 | 38 | -1.0% | -10.1% | 89% | -0.2% | +27.1% | 50% | 26% | -7.8% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | G20 | 75 | -1.7% | -10.7% | 92% | +11.8% | +41.6% | 59% | 36% | -7.8% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | G20.Q50.G50 | 20 | -2.0% | -14.7% | 85% | -0.2% | +27.8% | 50% | 30% | -7.8% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | G25.Q50.G50 | 25 | -3.3% | -13.8% | 84% | +3.9% | +25.0% | 52% | 28% | -7.8% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | G20.Q50.B50 | 20 | -4.6% | -14.7% | 85% | +7.9% | +19.4% | 55% | 30% | -7.8% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | G10.Q75 | 29 | -5.5% | -15.7% | 83% | +3.9% | +24.6% | 52% | 31% | -7.8% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | G10.Q67 | 26 | -4.8% | -13.0% | 81% | -0.2% | +25.1% | 50% | 31% | -7.8% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | G15.Q75 | 43 | -4.2% | -14.4% | 88% | +7.7% | +33.0% | 53% | 33% | -7.8% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | G15.Q67 | 39 | -3.4% | -10.7% | 87% | -4.1% | +33.0% | 49% | 31% | -7.8% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | G20.Q75.G50 | 29 | -4.2% | -15.7% | 86% | +3.9% | +25.0% | 52% | 31% | -7.8% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | G15.Q75.G67 | 29 | -5.5% | -15.7% | 83% | +3.9% | +24.6% | 52% | 31% | -7.8% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | G15.Q75.G50 | 22 | -6.2% | -17.0% | 86% | +10.7% | +24.9% | 55% | 27% | -7.8% | +29.4% |
| Oct 2026 → Nov 2026 (-20%) | 20/15/15/10/15/10 | 39 | -19.0% | -30.8% | 28% |  |  | 0% |  | -4.0% |  |
| Oct 2026 → Nov 2026 (-20%) | 50/50/0/0/0/0 | 39 | -20.8% | -35.8% | 26% |  |  | 0% |  | -4.0% |  |
| Oct 2026 → Nov 2026 (-20%) | 30/30/25/5/5/0 | 39 | -20.8% | -33.2% | 28% |  |  | 0% |  | -4.0% |  |
| Oct 2026 → Nov 2026 (-20%) | 30/30/20/10/10/0 | 39 | -19.0% | -30.8% | 36% |  |  | 0% |  | -4.0% |  |
| Oct 2026 → Nov 2026 (-20%) | 35/35/25/2.5/2.5/0 | 39 | -20.8% | -29.8% | 28% |  |  | 0% |  | -4.0% |  |
| Oct 2026 → Nov 2026 (-20%) | 22/35/24/6/7/6 | 39 | -12.0% | -32.9% | 36% |  |  | 0% |  | -4.0% |  |
| Oct 2026 → Nov 2026 (-20%) | 0/0/33/33/0/33 | 39 | -0.8% | -14.1% | 46% |  |  | 0% |  | -4.0% |  |
| Oct 2026 → Nov 2026 (-20%) | G20.Q50 | 39 | -19.2% | -29.8% | 28% |  |  | 0% |  | -4.0% |  |
| Oct 2026 → Nov 2026 (-20%) | G15.Q50 | 30 | -22.4% | -34.3% | 30% |  |  | 0% |  | -4.0% |  |
| Oct 2026 → Nov 2026 (-20%) | G10.Q50 | 20 | -25.8% | -37.5% | 20% |  |  | 0% |  | -4.0% |  |
| Oct 2026 → Nov 2026 (-20%) | G20.Q33 | 26 | -19.6% | -36.0% | 27% |  |  | 0% |  | -4.0% |  |
| Oct 2026 → Nov 2026 (-20%) | G20+Q50 | 53 | -19.0% | -29.3% | 30% |  |  | 0% |  | -4.0% |  |
| Oct 2026 → Nov 2026 (-20%) | Q30.G33 | 38 | -19.6% | -34.3% | 26% |  |  | 0% |  | -4.0% |  |
| Oct 2026 → Nov 2026 (-20%) | G20 | 77 | -12.0% | -28.3% | 31% |  |  | 0% |  | -4.0% |  |
| Oct 2026 → Nov 2026 (-20%) | G20.Q50.G50 | 20 | -25.8% | -37.5% | 20% |  |  | 0% |  | -4.0% |  |
| Oct 2026 → Nov 2026 (-20%) | G25.Q50.G50 | 25 | -24.7% | -36.2% | 28% |  |  | 0% |  | -4.0% |  |
| Oct 2026 → Nov 2026 (-20%) | G20.Q50.B50 | 20 | -25.8% | -35.6% | 20% |  |  | 0% |  | -4.0% |  |
| Oct 2026 → Nov 2026 (-20%) | G10.Q75 | 30 | -25.5% | -36.0% | 23% |  |  | 0% |  | -4.0% |  |
| Oct 2026 → Nov 2026 (-20%) | G10.Q67 | 27 | -24.7% | -37.0% | 26% |  |  | 0% |  | -4.0% |  |
| Oct 2026 → Nov 2026 (-20%) | G15.Q75 | 44 | -19.6% | -30.6% | 32% |  |  | 0% |  | -4.0% |  |
| Oct 2026 → Nov 2026 (-20%) | G15.Q67 | 39 | -20.0% | -33.2% | 33% |  |  | 0% |  | -4.0% |  |
| Oct 2026 → Nov 2026 (-20%) | G20.Q75.G50 | 30 | -22.8% | -36.0% | 27% |  |  | 0% |  | -4.0% |  |
| Oct 2026 → Nov 2026 (-20%) | G15.Q75.G67 | 30 | -25.5% | -36.0% | 23% |  |  | 0% |  | -4.0% |  |
| Oct 2026 → Nov 2026 (-20%) | G15.Q75.G50 | 23 | -24.7% | -35.8% | 22% |  |  | 0% |  | -4.0% |  |

**Average across the crashes (equal weight per crash):**

| Weights | Crashes | Median fall | Back within 12M | Median 12M from trough | Mean 12M from trough | Positive 12M | Beat S&P 12M |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0/0/33/33/0/33 | 6 | -7.4% | 73% | +36.4% | +45.5% | 75% | 58% |
| 20/15/15/10/15/10 | 6 | -15.6% | 70% | +47.1% | +60.3% | 75% | 68% |
| 22/35/24/6/7/6 | 6 | -12.4% | 69% | +44.0% | +59.5% | 74% | 65% |
| 30/30/20/10/10/0 | 6 | -14.2% | 68% | +46.0% | +60.7% | 74% | 65% |
| 30/30/25/5/5/0 | 6 | -13.6% | 66% | +43.8% | +60.7% | 73% | 66% |
| 35/35/25/2.5/2.5/0 | 6 | -13.8% | 66% | +43.1% | +61.4% | 73% | 64% |
| 50/50/0/0/0/0 | 6 | -16.6% | 58% | +44.9% | +61.3% | 73% | 62% |
| G10.Q50 | 6 | -15.5% | 59% | +44.3% | +52.9% | 72% | 57% |
| G10.Q67 | 6 | -14.8% | 60% | +43.9% | +57.8% | 74% | 60% |
| G10.Q75 | 6 | -15.2% | 59% | +45.1% | +56.4% | 73% | 61% |
| G15.Q50 | 6 | -16.1% | 61% | +41.2% | +52.4% | 72% | 58% |
| G15.Q67 | 6 | -13.2% | 62% | +43.4% | +56.9% | 72% | 61% |
| G15.Q75 | 6 | -13.3% | 62% | +46.3% | +57.1% | 73% | 61% |
| G15.Q75.G50 | 6 | -15.1% | 59% | +45.6% | +59.7% | 73% | 57% |
| G15.Q75.G67 | 6 | -14.0% | 60% | +45.3% | +58.7% | 73% | 61% |
| G20 | 6 | -17.9% | 59% | +46.4% | +61.9% | 73% | 63% |
| G20+Q50 | 6 | -18.4% | 61% | +50.0% | +57.7% | 73% | 62% |
| G20.Q33 | 6 | -18.9% | 61% | +55.5% | +65.5% | 73% | 66% |
| G20.Q50 | 6 | -18.7% | 60% | +55.5% | +64.0% | 73% | 68% |
| G20.Q50.B50 | 6 | -20.5% | 60% | +59.5% | +69.6% | 73% | 69% |
| G20.Q50.G50 | 6 | -18.2% | 59% | +58.0% | +69.4% | 73% | 70% |
| G20.Q75.G50 | 6 | -16.2% | 61% | +43.8% | +58.9% | 74% | 58% |
| G25.Q50.G50 | 6 | -16.2% | 61% | +43.4% | +54.5% | 73% | 59% |
| Q30.G33 | 6 | -16.8% | 60% | +36.6% | +45.8% | 73% | 56% |

**The portfolio (event-driven rule) through and after each crash:**

| Episode | Weights | Portfolio in the crash (breaker on) | 12M after trough, breaker on | 12M after trough, no breaker | S&P 12M |
|---|---|---:|---:|---:|---:|
| Oct 2007 → Nov 2008 (-54%) | 20/15/15/10/15/10 | +0.0% | +31.6% | +35.3% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | 50/50/0/0/0/0 | +0.0% | +19.5% | +22.8% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | 30/30/25/5/5/0 | +0.0% | +20.3% | +23.7% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | 30/30/20/10/10/0 | +0.0% | +22.1% | +25.5% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | 35/35/25/2.5/2.5/0 | +0.0% | +21.3% | +24.6% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | 22/35/24/6/7/6 | +0.0% | +21.8% | +25.2% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | 0/0/33/33/0/33 | +0.0% | +27.0% | +20.6% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | G20.Q50 | +0.0% | +44.1% | +52.8% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | G15.Q50 | +0.0% | +41.1% | +41.1% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | G10.Q50 | +0.0% | +54.1% | +54.1% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | G20.Q33 | +0.0% | +49.4% | +55.5% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | G20+Q50 | +0.0% | +43.9% | +52.5% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | Q30.G33 | +0.0% | +47.3% | +53.2% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | G20 | +0.0% | +17.9% | +11.1% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | G20.Q50.G50 | +0.0% | +54.1% | +54.1% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | G25.Q50.G50 | +0.0% | +49.9% | +49.9% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | G20.Q50.B50 | +0.0% | +51.9% | +51.9% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | G10.Q75 | +0.0% | +26.0% | +29.5% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | G10.Q67 | +0.0% | +46.8% | +46.8% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | G15.Q75 | +0.0% | +21.3% | +37.1% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | G15.Q67 | +0.0% | +29.6% | +33.2% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | G20.Q75.G50 | +0.0% | +32.3% | +36.0% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | G15.Q75.G67 | +0.0% | +26.0% | +29.5% | +22.2% |
| Oct 2007 → Nov 2008 (-54%) | G15.Q75.G50 | +0.0% | +23.9% | +27.3% | +22.2% |
| Aug 2018 → Dec 2018 (-23%) | 20/15/15/10/15/10 | -9.5% | +36.9% | +36.7% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | 50/50/0/0/0/0 | -4.9% | +58.2% | +57.3% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | 30/30/25/5/5/0 | -4.4% | +47.6% | +46.7% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | 30/30/20/10/10/0 | -4.8% | +42.5% | +41.6% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | 35/35/25/2.5/2.5/0 | -6.0% | +48.0% | +47.3% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | 22/35/24/6/7/6 | -4.6% | +43.8% | +43.2% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | 0/0/33/33/0/33 | -7.5% | +27.3% | +26.5% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | G20.Q50 | -7.0% | +49.9% | +49.8% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | G15.Q50 | -5.3% | +45.6% | +46.2% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | G10.Q50 | -1.9% | +45.5% | +46.1% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | G20.Q33 | -7.7% | +46.4% | +46.7% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | G20+Q50 | -4.9% | +49.5% | +49.1% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | Q30.G33 | -9.9% | +45.3% | +45.5% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | G20 | -4.7% | +46.2% | +44.9% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | G20.Q50.G50 | -1.9% | +54.2% | +54.9% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | G25.Q50.G50 | -8.3% | +46.8% | +47.4% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | G20.Q50.B50 | -2.9% | +38.8% | +39.4% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | G10.Q75 | -2.3% | +44.7% | +44.0% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | G10.Q67 | -2.0% | +44.3% | +44.0% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | G15.Q75 | -4.4% | +45.0% | +44.7% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | G15.Q67 | -4.0% | +43.5% | +43.2% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | G20.Q75.G50 | -1.8% | +49.4% | +49.1% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | G15.Q75.G67 | -2.3% | +48.1% | +47.8% | +28.9% |
| Aug 2018 → Dec 2018 (-23%) | G15.Q75.G50 | +0.3% | +63.3% | +62.5% | +28.9% |
| Feb 2020 → Mar 2020 (-28%) | 20/15/15/10/15/10 | -14.7% | +84.6% | +87.6% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | 50/50/0/0/0/0 | -18.0% | +125.4% | +121.5% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | 30/30/25/5/5/0 | -17.9% | +101.0% | +101.3% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | 30/30/20/10/10/0 | -17.8% | +100.9% | +101.1% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | 35/35/25/2.5/2.5/0 | -19.1% | +113.4% | +112.8% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | 22/35/24/6/7/6 | -16.9% | +103.8% | +103.9% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | 0/0/33/33/0/33 | -18.3% | +30.6% | +31.3% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | G20.Q50 | -15.5% | +90.8% | +91.8% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | G15.Q50 | -16.4% | +94.7% | +93.9% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | G10.Q50 | -16.4% | +108.0% | +106.5% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | G20.Q33 | -16.8% | +71.6% | +71.8% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | G20+Q50 | -13.7% | +92.8% | +93.8% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | Q30.G33 | -18.8% | +50.2% | +52.4% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | G20 | -17.2% | +98.6% | +98.2% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | G20.Q50.G50 | -15.7% | +114.5% | +112.2% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | G25.Q50.G50 | -17.2% | +110.3% | +108.1% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | G20.Q50.B50 | -18.8% | +116.3% | +112.9% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | G10.Q75 | -19.7% | +128.1% | +125.7% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | G10.Q67 | -18.4% | +113.2% | +111.0% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | G15.Q75 | -19.9% | +108.7% | +108.1% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | G15.Q67 | -19.1% | +105.0% | +104.1% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | G20.Q75.G50 | -18.9% | +109.0% | +107.3% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | G15.Q75.G67 | -18.9% | +119.5% | +117.7% | +53.7% |
| Feb 2020 → Mar 2020 (-28%) | G15.Q75.G50 | -18.4% | +132.9% | +131.0% | +53.7% |
| Nov 2021 → Dec 2022 (-36%) | 20/15/15/10/15/10 | -11.4% | +28.1% | +39.4% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | 50/50/0/0/0/0 | -23.3% | +35.8% | +44.7% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | 30/30/25/5/5/0 | -17.8% | +28.7% | +44.9% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | 30/30/20/10/10/0 | -16.6% | +26.8% | +42.9% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | 35/35/25/2.5/2.5/0 | -20.9% | +28.5% | +44.7% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | 22/35/24/6/7/6 | -17.3% | +23.1% | +38.8% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | 0/0/33/33/0/33 | -10.6% | +17.1% | +23.3% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | G20.Q50 | -14.6% | +28.1% | +44.8% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | G15.Q50 | -17.0% | +28.3% | +44.0% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | G10.Q50 | -20.0% | +26.0% | +38.4% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | G20.Q33 | -13.4% | +27.8% | +42.5% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | G20+Q50 | -15.4% | +26.8% | +43.6% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | Q30.G33 | -10.4% | +30.1% | +46.9% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | G20 | -16.1% | +35.3% | +46.0% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | G20.Q50.G50 | -19.5% | +30.8% | +43.8% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | G25.Q50.G50 | -17.1% | +27.4% | +40.0% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | G20.Q50.B50 | -17.9% | +30.6% | +43.4% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | G10.Q75 | -21.4% | +29.7% | +42.5% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | G10.Q67 | -18.9% | +27.6% | +40.2% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | G15.Q75 | -16.7% | +34.8% | +48.7% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | G15.Q67 | -16.5% | +26.5% | +42.0% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | G20.Q75.G50 | -21.0% | +27.5% | +40.1% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | G15.Q75.G67 | -21.0% | +27.6% | +40.2% | +24.2% |
| Nov 2021 → Dec 2022 (-36%) | G15.Q75.G50 | -20.4% | +26.4% | +41.0% | +24.2% |
| Feb 2025 → Apr 2025 (-23%) | 20/15/15/10/15/10 | -15.5% | +60.7% | +60.7% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | 50/50/0/0/0/0 | -17.8% | +77.8% | +77.8% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | 30/30/25/5/5/0 | -14.8% | +51.7% | +51.7% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | 30/30/20/10/10/0 | -13.9% | +56.2% | +56.2% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | 35/35/25/2.5/2.5/0 | -14.8% | +53.7% | +53.7% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | 22/35/24/6/7/6 | -13.5% | +54.4% | +54.4% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | 0/0/33/33/0/33 | -9.2% | +49.1% | +49.1% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | G20.Q50 | -14.3% | +90.3% | +90.3% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | G15.Q50 | -13.9% | +79.7% | +79.7% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | G10.Q50 | -17.2% | +96.9% | +96.9% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | G20.Q33 | -13.4% | +47.7% | +47.7% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | G20+Q50 | -12.9% | +71.6% | +71.6% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | Q30.G33 | -14.3% | +84.5% | +84.5% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | G20 | -14.5% | +64.1% | +64.1% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | G20.Q50.G50 | -16.8% | +112.5% | +112.5% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | G25.Q50.G50 | -17.0% | +107.7% | +107.7% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | G20.Q50.B50 | -12.6% | +59.7% | +59.7% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | G10.Q75 | -15.7% | +69.3% | +69.3% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | G10.Q67 | -16.3% | +90.5% | +90.5% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | G15.Q75 | -14.5% | +61.1% | +61.1% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | G15.Q67 | -12.3% | +72.2% | +72.2% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | G20.Q75.G50 | -16.6% | +57.6% | +57.6% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | G15.Q75.G67 | -17.2% | +69.7% | +69.7% | +29.4% |
| Feb 2025 → Apr 2025 (-23%) | G15.Q75.G50 | -18.8% | +51.0% | +51.0% | +29.4% |
| Oct 2026 → Nov 2026 (-20%) | 20/15/15/10/15/10 | -18.4% |  |  |  |
| Oct 2026 → Nov 2026 (-20%) | 50/50/0/0/0/0 | -20.1% |  |  |  |
| Oct 2026 → Nov 2026 (-20%) | 30/30/25/5/5/0 | -18.8% |  |  |  |
| Oct 2026 → Nov 2026 (-20%) | 30/30/20/10/10/0 | -19.5% |  |  |  |
| Oct 2026 → Nov 2026 (-20%) | 35/35/25/2.5/2.5/0 | -20.3% |  |  |  |
| Oct 2026 → Nov 2026 (-20%) | 22/35/24/6/7/6 | -19.1% |  |  |  |
| Oct 2026 → Nov 2026 (-20%) | 0/0/33/33/0/33 | -7.7% |  |  |  |
| Oct 2026 → Nov 2026 (-20%) | G20.Q50 | -19.6% |  |  |  |
| Oct 2026 → Nov 2026 (-20%) | G15.Q50 | -20.7% |  |  |  |
| Oct 2026 → Nov 2026 (-20%) | G10.Q50 | -19.8% |  |  |  |
| Oct 2026 → Nov 2026 (-20%) | G20.Q33 | -17.7% |  |  |  |
| Oct 2026 → Nov 2026 (-20%) | G20+Q50 | -20.7% |  |  |  |
| Oct 2026 → Nov 2026 (-20%) | Q30.G33 | -16.4% |  |  |  |
| Oct 2026 → Nov 2026 (-20%) | G20 | -18.9% |  |  |  |
| Oct 2026 → Nov 2026 (-20%) | G20.Q50.G50 | -20.5% |  |  |  |
| Oct 2026 → Nov 2026 (-20%) | G25.Q50.G50 | -19.6% |  |  |  |
| Oct 2026 → Nov 2026 (-20%) | G20.Q50.B50 | -19.7% |  |  |  |
| Oct 2026 → Nov 2026 (-20%) | G10.Q75 | -19.3% |  |  |  |
| Oct 2026 → Nov 2026 (-20%) | G10.Q67 | -19.3% |  |  |  |
| Oct 2026 → Nov 2026 (-20%) | G15.Q75 | -20.3% |  |  |  |
| Oct 2026 → Nov 2026 (-20%) | G15.Q67 | -20.3% |  |  |  |
| Oct 2026 → Nov 2026 (-20%) | G20.Q75.G50 | -19.3% |  |  |  |
| Oct 2026 → Nov 2026 (-20%) | G15.Q75.G67 | -19.3% |  |  |  |
| Oct 2026 → Nov 2026 (-20%) | G15.Q75.G50 | -21.0% |  |  |  |

**Average across the crashes:**

| Weights | Portfolio in the crash (breaker on) | 12M after trough, breaker on | 12M after trough, no breaker |
|---|---:|---:|---:|
| 0/0/33/33/0/33 | -8.9% | +30.2% | +30.2% |
| 20/15/15/10/15/10 | -11.6% | +48.4% | +51.9% |
| 22/35/24/6/7/6 | -11.9% | +49.4% | +53.1% |
| 30/30/20/10/10/0 | -12.1% | +49.7% | +53.5% |
| 30/30/25/5/5/0 | -12.3% | +49.9% | +53.7% |
| 35/35/25/2.5/2.5/0 | -13.5% | +53.0% | +56.6% |
| 50/50/0/0/0/0 | -14.0% | +63.3% | +64.8% |
| G10.Q50 | -12.6% | +66.1% | +68.4% |
| G10.Q67 | -12.5% | +64.5% | +66.5% |
| G10.Q75 | -13.1% | +59.6% | +62.2% |
| G15.Q50 | -12.2% | +57.9% | +61.0% |
| G15.Q67 | -12.0% | +55.4% | +58.9% |
| G15.Q75 | -12.6% | +54.2% | +60.0% |
| G15.Q75.G50 | -13.1% | +59.5% | +62.5% |
| G15.Q75.G67 | -13.1% | +58.2% | +61.0% |
| G20 | -11.9% | +52.4% | +52.9% |
| G20+Q50 | -11.3% | +56.9% | +62.1% |
| G20.Q33 | -11.5% | +48.6% | +52.8% |
| G20.Q50 | -11.8% | +60.7% | +65.9% |
| G20.Q50.B50 | -12.0% | +59.5% | +61.5% |
| G20.Q50.G50 | -12.4% | +73.2% | +75.5% |
| G20.Q75.G50 | -12.9% | +55.2% | +58.0% |
| G25.Q50.G50 | -13.2% | +68.4% | +70.6% |
| Q30.G33 | -11.6% | +51.5% | +56.5% |