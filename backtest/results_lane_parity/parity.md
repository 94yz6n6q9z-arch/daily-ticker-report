# Parity: live lane code vs the backtest's trades

Backtest variant: Caution/Exit; lane; breaker 10% ex NASDAQ crashes 10%: block + leash (50-day), branded exempt; 1-session grace before a crash is confirmed

Cyclical trades entered from 2025-05-30: backtest 31, live replay 29; same ticker and entry day: 21; of those with the same exit day: 21.

## Same entry day

   ticker      entry    exit_bt  exit_live    ret_bt  ret_live   channel                                                                                                            why
000660.KS 2025-06-16 2026-07-01 2026-07-01  8.137645     9.366 parabolic PCB stop broken: close 2,510,832.50 under the stop 2,523,192.93 (-12% from the highest close 2,862,937.50; bra
      ADI 2025-08-26 2025-11-21 2025-11-21 -0.087592    -0.088       NaN                                         complex breaker on and the close (228.73) is under the 50-day (235.09)
      ADI 2025-12-05 2026-07-02 2026-07-02  0.353468     0.353       NaN                                         complex breaker on and the close (374.83) is under the 50-day (405.59)
     ALAB 2025-07-25 2025-10-20 2025-10-20  0.278819     0.279       NaN                                                                                            5th session in Exit
      AMD 2025-09-17 2025-11-21 2025-11-21  0.280347     0.280       NaN                                         complex breaker on and the close (203.78) is under the 50-day (214.51)
      AMD 2025-12-24 2026-02-10 2026-02-10 -0.006836    -0.007       NaN                                                                                         5th session in Caution
     CRDO 2025-12-01 2025-12-18 2025-12-18 -0.190265    -0.190       NaN                                                                                         5th session in Caution
     ENTG 2026-10-07 2026-10-15 2026-10-15 -0.116943    -0.117       NaN                                         complex breaker on and the close (146.77) is under the 50-day (147.77)
     KLAC 2025-06-13 2025-11-21 2025-11-21  0.269323     0.269       NaN                                         complex breaker on and the close (109.14) is under the 50-day (111.20)
     LRCX 2025-06-26 2025-11-21 2025-11-21  0.475957     0.476       NaN                                         complex breaker on and the close (141.77) is under the 50-day (143.25)
     MRVL 2026-10-07 2026-10-16 2026-10-16 -0.199523    -0.200       NaN                                         complex breaker on and the close (227.83) is under the 50-day (241.00)
       MU 2025-08-21 2026-07-01 2026-07-01  7.928045     7.928 parabolic PCB stop broken: close 1,031.76 under the stop 1,092.68 (-15% from the highest close 1,212.94; branded 2026-02
     NTAP 2026-05-28 2026-10-30 2026-10-30  0.406149     0.406       NaN                                         complex breaker on and the close (199.18) is under the 50-day (204.87)
     NVDA 2025-07-09 2025-11-21 2025-11-21  0.098293     0.098       NaN                                         complex breaker on and the close (178.17) is under the 50-day (185.72)
  NVMI.TA 2025-12-03 2026-07-02 2026-07-02  0.599633     0.468       NaN                                 complex breaker on and the close (149,300.00) is under the 50-day (152,854.60)
     SNDK 2026-01-15 2026-07-02 2026-07-02  3.264000     3.264 parabolic   PCB stop broken: close 218.12 under the stop 254.03 (-25% from the highest close 291.88; branded 2026-02-23)
      STX 2025-07-24 2025-11-21 2025-11-21  0.559869     0.560       NaN                                         complex breaker on and the close (235.79) is under the 50-day (237.88)
      TER 2025-11-11 2026-07-02 2026-07-02  1.085783     1.086       NaN                                         complex breaker on and the close (368.71) is under the 50-day (384.22)
      TER 2026-10-07 2026-10-13 2026-10-13 -0.076473    -0.076       NaN                                         complex breaker on and the close (380.05) is under the 50-day (383.19)
      WDC 2025-08-05 2026-02-24 2026-02-24  2.574667     2.575 parabolic    PCB stop broken: close 270.14 under the stop 275.61 (-9% from the highest close 296.09; branded 2025-10-06)
      WDC 2026-03-17 2026-07-07 2026-07-07  0.696054     0.696 parabolic   PCB stop broken: close 531.65 under the stop 538.54 (-29% from the highest close 745.59; branded 2026-06-17)

## In the backtest only

   ticker      entry    exit_bt    ret_bt channel entry_channel
005930.KS 2026-04-08 2026-07-02  0.313994     NaN           NaN
   8035.T 2025-11-03 2025-11-21 -0.136491     NaN           NaN
   8035.T 2026-05-07 2026-07-24  0.157363     NaN           NaN
     AMAT 2025-10-21 2026-07-20  1.336473     NaN           NaN
  ASML.AS 2026-06-04 2026-07-27 -0.062029     NaN           NaN
     CRDO 2025-07-01 2025-11-21  0.524034     NaN           NaN
     CRDO 2026-06-25 2026-07-15 -0.154050     NaN           NaN
     NTAP 2025-09-08 2025-11-21 -0.110615     NaN           NaN
  NVMI.TA 2025-07-14 2025-11-21  0.016415     NaN           NaN
       ON 2026-01-14 2026-07-02  0.505776     NaN           NaN

## In the live replay only

 ticker      entry  exit_live  ret_live                                                                 how                                                                           why
2330.TW 2025-08-13 2025-11-21     0.159        up-cycle gate open and 5th session in a buy state (Breakout)    complex breaker on and the close (1,363.70) is under the 50-day (1,389.89)
 8035.T 2025-11-06 2026-07-24     0.902 up-cycle gate open and 5th session in a buy state (Confirmed trend)  complex breaker on and the close (12,439.66) is under the 50-day (12,699.65)
   AMAT 2025-09-26 2026-07-20     1.589        up-cycle gate open and 5th session in a buy state (Breakout)        complex breaker on and the close (524.35) is under the 50-day (526.09)
   AVGO 2026-01-02 2026-02-04    -0.114 up-cycle gate open and 5th session in a buy state (Confirmed trend)                                                        5th session in Caution
   INTC 2025-09-09 2025-11-21     0.412 up-cycle gate open and 5th session in a buy state (Confirmed trend)          complex breaker on and the close (34.50) is under the 50-day (35.63)
   MPWR 2025-09-09 2025-11-21     0.019 up-cycle gate open and 5th session in a buy state (Confirmed trend)        complex breaker on and the close (866.54) is under the 50-day (950.25)
NVMI.TA 2025-07-25 2025-11-21     0.075 up-cycle gate open and 5th session in a buy state (Confirmed trend) complex breaker on and the close (95,010.00) is under the 50-day (104,620.40)
TSEM.TA 2025-12-05 2026-07-02     0.931 up-cycle gate open and 5th session in a buy state (Confirmed trend)  complex breaker on and the close (70,910.00) is under the 50-day (72,783.20)
