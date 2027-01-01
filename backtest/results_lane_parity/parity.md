# Parity: live lane code vs the backtest's trades

Backtest variant: Caution/Exit; lane; breaker 10% ex shocks: block + leash (50-day), branded exempt

Cyclical trades entered from 2025-05-30: backtest 27, live replay 23; same ticker and entry day: 14; of those with the same exit day: 12.

## Same entry day

   ticker      entry    exit_bt  exit_live   ret_bt  ret_live   channel                                                                                                            why
000660.KS 2025-06-16 2026-07-01 2026-07-01 8.137645     9.366 parabolic PCB stop broken: close 2,510,832.50 under the stop 2,523,192.93 (-12% from the highest close 2,862,937.50; bra
      ADI 2025-08-26 2026-07-02 2026-07-02 0.495219     0.495       NaN                                         complex breaker on and the close (374.83) is under the 50-day (405.59)
     ALAB 2025-07-25 2025-10-20 2025-10-20 0.278819     0.279       NaN                                                                                            5th session in Exit
      AMD 2025-09-17 2025-11-25 2026-02-10 0.295112     0.342       NaN                                                                                         5th session in Caution
     KLAC 2025-06-13 2026-07-17 2026-07-17 1.467773     1.468       NaN                                         complex breaker on and the close (212.19) is under the 50-day (217.00)
     LRCX 2025-06-26 2026-07-13 2026-07-13 2.425714     2.426       NaN                                         complex breaker on and the close (329.04) is under the 50-day (329.89)
       MU 2025-08-21 2026-07-01 2026-07-01 7.928045     7.928 parabolic PCB stop broken: close 1,031.76 under the stop 1,092.68 (-15% from the highest close 1,212.94; branded 2026-02
     NTAP 2026-05-28 2026-10-30 2026-10-30 0.406149     0.406       NaN                                         complex breaker on and the close (199.18) is under the 50-day (204.87)
     NVDA 2025-07-09 2025-11-25 2026-03-05 0.091785     0.126       NaN                                                                                         5th session in Caution
     SNDK 2026-01-15 2026-07-02 2026-07-02 3.264000     3.264 parabolic   PCB stop broken: close 218.12 under the stop 254.03 (-25% from the highest close 291.88; branded 2026-02-23)
      STX 2025-07-24 2026-07-02 2026-07-02 4.414344     4.414       NaN                                         complex breaker on and the close (818.45) is under the 50-day (837.93)
      TER 2025-11-11 2026-07-02 2026-07-02 1.085783     1.086       NaN                                         complex breaker on and the close (368.71) is under the 50-day (384.22)
      WDC 2025-08-05 2026-02-24 2026-02-24 2.574667     2.575 parabolic    PCB stop broken: close 270.14 under the stop 275.61 (-9% from the highest close 296.09; branded 2025-10-06)
      WDC 2026-03-17 2026-07-07 2026-07-07 0.696054     0.696 parabolic   PCB stop broken: close 531.65 under the stop 538.54 (-29% from the highest close 745.59; branded 2026-06-17)

## In the backtest only

   ticker      entry    exit_bt    ret_bt channel entry_channel
005930.KS 2026-04-08 2026-07-02  0.313994     NaN           NaN
   8035.T 2025-10-22 2025-11-25 -0.020499     NaN           NaN
   8035.T 2026-05-28 2026-07-24  0.166460     NaN           NaN
     AMAT 2025-10-21 2026-07-20  1.336473     NaN           NaN
      AMD 2025-12-24 2026-02-10 -0.006836     NaN           NaN
     AVGO 2026-01-02 2026-02-04 -0.113831     NaN           NaN
     CRDO 2025-07-01 2025-12-18  0.582031     NaN           NaN
     CRDO 2026-06-25 2026-07-15 -0.154050     NaN           NaN
     MCHP 2026-04-28 2026-07-02  0.009551     NaN           NaN
     NTAP 2025-09-08 2025-11-21 -0.110615     NaN           NaN
  NVMI.TA 2025-07-14 2025-11-25  0.026337     NaN           NaN
  NVMI.TA 2025-12-03 2026-07-02  0.599633     NaN           NaN
       ON 2026-01-14 2026-07-02  0.505776     NaN           NaN

## In the live replay only

 ticker      entry  exit_live  ret_live                                                                 how                                                                            why
2330.TW 2025-08-13 2026-07-17     0.934        up-cycle gate open and 5th session in a buy state (Breakout)     complex breaker on and the close (2,275.74) is under the 50-day (2,331.35)
 8035.T 2025-11-07 2026-07-24     0.928 up-cycle gate open and 5th session in a buy state (Confirmed trend)   complex breaker on and the close (12,439.66) is under the 50-day (12,699.65)
   AMAT 2025-09-26 2026-07-20     1.589        up-cycle gate open and 5th session in a buy state (Breakout)         complex breaker on and the close (524.35) is under the 50-day (526.09)
   ENTG 2026-10-07 2026-10-15    -0.117 up-cycle gate open and 5th session in a buy state (Confirmed trend)         complex breaker on and the close (146.77) is under the 50-day (147.77)
   INTC 2025-09-09 2026-07-07     3.517 up-cycle gate open and 5th session in a buy state (Confirmed trend)         complex breaker on and the close (110.39) is under the 50-day (115.39)
   MPWR 2025-09-09 2026-07-02     0.512 up-cycle gate open and 5th session in a buy state (Confirmed trend)     complex breaker on and the close (1,286.26) is under the 50-day (1,537.85)
   MRVL 2026-10-07 2026-10-16    -0.200 up-cycle gate open and 5th session in a buy state (Confirmed trend)         complex breaker on and the close (227.83) is under the 50-day (241.00)
NVMI.TA 2025-07-28 2026-07-02     0.653 up-cycle gate open and 5th session in a buy state (Confirmed trend) complex breaker on and the close (149,300.00) is under the 50-day (152,854.60)
    TER 2026-10-07 2026-10-13    -0.076 up-cycle gate open and 5th session in a buy state (Confirmed trend)         complex breaker on and the close (380.05) is under the 50-day (383.19)
