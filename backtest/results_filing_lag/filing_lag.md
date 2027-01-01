# FMP filing dates — how many quarters were visible too early

_1299 cache files (_L120), 103,371 quarters with revenue; bad = filing date missing, before the period end, or within 10 days of it_

## By era and filer type

| filer | era | quarters | bad | share bad | median real filing lag | 90th pct | median earnings-release lag |
|---|---|---|---|---|---|---|---|
| US filer | –2004 | 10,501 | 1,359 | 13% | 44 d | 85 d | 25 d |
| US filer | 2005–07 | 4,358 | 452 | 10% | 39 d | 60 d | 26 d |
| US filer | 2008–10 | 4,554 | 352 | 8% | 37 d | 57 d | 28 d |
| US filer | 2011–14 | 6,574 | 546 | 8% | 37 d | 57 d | 28 d |
| US filer | 2015–19 | 8,909 | 532 | 6% | 35 d | 55 d | 29 d |
| US filer | 2020– | 13,220 | 398 | 3% | 34 d | 53 d | 30 d |
| foreign filer, in this run's ADR map | –2004 | 2,392 | 2,010 | 84% | 54 d | 179 d | 37 d |
| foreign filer, in this run's ADR map | 2005–07 | 1,020 | 717 | 70% | 44 d | 139 d | 34 d |
| foreign filer, in this run's ADR map | 2008–10 | 1,162 | 790 | 68% | 43 d | 91 d | 37 d |
| foreign filer, in this run's ADR map | 2011–14 | 1,683 | 1,085 | 64% | 40 d | 89 d | 35 d |
| foreign filer, in this run's ADR map | 2015–19 | 2,236 | 1,394 | 62% | 40 d | 86 d | 33 d |
| foreign filer, in this run's ADR map | 2020– | 3,122 | 1,552 | 50% | 39 d | 79 d | 34 d |
| foreign filer, outside the map | –2004 | 4,184 | 3,723 | 89% | 45 d | 171 d | 90 d |
| foreign filer, outside the map | 2005–07 | 2,148 | 1,872 | 87% | 45 d | 178 d | 80 d |
| foreign filer, outside the map | 2008–10 | 4,275 | 3,980 | 93% | 51 d | 173 d | 91 d |
| foreign filer, outside the map | 2011–14 | 7,631 | 7,193 | 94% | 48 d | 119 d | 91 d |
| foreign filer, outside the map | 2015–19 | 10,552 | 9,904 | 94% | 44 d | 117 d | 40 d |
| foreign filer, outside the map | 2020– | 14,850 | 13,653 | 92% | 43 d | 108 d | 40 d |

## Where the bad ones sit

| filer | 0-9 days | 10-29 | 30-59 | 60-89 | 90+ | before the period end | missing |
|---|---|---|---|---|---|---|---|
| US filer | 3,598 | 8,446 | 32,215 | 3,066 | 750 | 41 | 0 |
| foreign filer, in this run's ADR map | 7,518 | 775 | 2,262 | 591 | 439 | 30 | 0 |
| foreign filer, outside the map | 40,291 | 671 | 1,565 | 378 | 701 | 32 | 2 |

Bad quarters with an earnings-release date on file: 39,474; the release came a median 42 days after the period end (90th percentile 92). The fallback (period end + 60 days) is later than the release in 64% of them.

## Bad quarters: what else dates them

| filer | era | bad quarters | acceptedDate 10+ days after the period end | earnings release on file | median release lag | 90th pct | neither |
|---|---|---|---|---|---|---|---|
| US filer | –2004 | 1,359 | 0% | 85% | 29 d | 92 d | 15% |
| US filer | 2005–07 | 452 | 0% | 83% | 34 d | 92 d | 17% |
| US filer | 2008–10 | 352 | 1% | 78% | 35 d | 92 d | 22% |
| US filer | 2011–14 | 546 | 0% | 81% | 39 d | 92 d | 19% |
| US filer | 2015–19 | 532 | 0% | 79% | 90 d | 92 d | 21% |
| US filer | 2020– | 398 | 0% | 75% | 49 d | 92 d | 25% |
| foreign filer, in this run's ADR map | –2004 | 2,010 | 0% | 75% | 38 d | 92 d | 25% |
| foreign filer, in this run's ADR map | 2005–07 | 717 | 0% | 86% | 34 d | 92 d | 14% |
| foreign filer, in this run's ADR map | 2008–10 | 790 | 0% | 79% | 37 d | 92 d | 21% |
| foreign filer, in this run's ADR map | 2011–14 | 1,085 | 0% | 84% | 36 d | 92 d | 16% |
| foreign filer, in this run's ADR map | 2015–19 | 1,394 | 0% | 93% | 32 d | 60 d | 7% |
| foreign filer, in this run's ADR map | 2020– | 1,552 | 0% | 95% | 33 d | 47 d | 5% |
| foreign filer, outside the map | –2004 | 3,723 | 0% | 48% | 91 d | 92 d | 52% |
| foreign filer, outside the map | 2005–07 | 1,872 | 0% | 53% | 91 d | 92 d | 47% |
| foreign filer, outside the map | 2008–10 | 3,980 | 0% | 65% | 91 d | 92 d | 35% |
| foreign filer, outside the map | 2011–14 | 7,193 | 0% | 68% | 91 d | 92 d | 32% |
| foreign filer, outside the map | 2015–19 | 9,904 | 0% | 78% | 40 d | 92 d | 22% |
| foreign filer, outside the map | 2020– | 13,653 | 0% | 89% | 40 d | 90 d | 11% |

Date fields present on the statement rows: acceptedDate,date,filingDate: 103,371

Good quarters with a release on file: 51,186; the release came before or on the filing day in 98% (median release 29 d, median filing 38 d after the period end).

## Symbols

- every quarter bad: 586 symbols (ASMXF, MKTAY, TMTNF, KUBTF, KNBWY, BOMBF, PWCDF, TTDKF, NTIOF, CCDBF, CDNTF, NHYKF, FUJIF, DASTF, WNGRF, VLVLY, IGIFF, LBLCF, SAPIF, FQVLF, BDNNY, GPAGF, ORKLF, HLTOF, SCMWY, BESIY, REPYY, YZCHF, SEOAY, TELNY, BEP, SMAWF, BAYRY, CGMBF, HSHCY, EDVMF, AHCHY, TSGTF, FYGGY, JIAXF)
- more than half bad: 744 symbols
- none bad: 210 of 1289 symbols
- US filer: 500 symbols — every quarter bad 1, more than half bad 28, none bad 206
- foreign filer, in this run's ADR map: 125 symbols — every quarter bad 15, more than half bad 84, none bad 0
- foreign filer, outside the map: 664 symbols — every quarter bad 570, more than half bad 632, none bad 4

US filers with the most bad quarters: EG (108/120), CI (88/120), COHR (87/120), EVRG (86/120), LIN (85/120), MRVL (84/107), DD (83/120), BVN (74/119), MDT (72/120), CCEP (69/81), STE (67/120), ETN (63/120), SW (60/71), FTI (59/101), CDW (55/120), WCN (54/115), GOOG (54/99), GOOGL (54/99), TT (50/120), BAP (49/115), CPAMF (49/49), CHKP (47/120), NBIS (47/67), AWK (45/120), VMC (44/120), BNY (43/120), PSA (42/120), AVGO (39/74), CRH (38/79), DUK (37/120), CEG (37/57), EXE (35/119), TEVA (35/120), FERG (32/55), ACN (31/101), BLK (31/111), RF (30/120), ICE (29/83), TPL (29/120), RCL (26/120)

## US filers by year (share of quarters bad)

2003: 10%, 2004: 10%, 2005: 11%, 2006: 12%, 2007: 9%, 2008: 7%, 2009: 9%, 2010: 7%, 2011: 8%, 2012: 8%, 2013: 8%, 2014: 9%, 2015: 7%, 2016: 6%, 2017: 6%, 2018: 5%, 2019: 5%, 2020: 6%, 2021: 4%, 2022: 3%, 2023: 3%, 2024: 2%, 2025: 1%, 2026: 1%

## foreign filer, in this run's ADR map by year

2003: 67%, 2004: 68%, 2005: 72%, 2006: 69%, 2007: 70%, 2008: 70%, 2009: 66%, 2010: 68%, 2011: 66%, 2012: 66%, 2013: 63%, 2014: 63%, 2015: 60%, 2016: 62%, 2017: 65%, 2018: 63%, 2019: 61%, 2020: 59%, 2021: 63%, 2022: 62%, 2023: 57%, 2024: 51%, 2025: 28%, 2026: 22%

## foreign filer, outside the map by year

2003: 87%, 2004: 87%, 2005: 87%, 2006: 87%, 2007: 88%, 2008: 91%, 2009: 94%, 2010: 94%, 2011: 94%, 2012: 94%, 2013: 94%, 2014: 94%, 2015: 94%, 2016: 94%, 2017: 94%, 2018: 94%, 2019: 93%, 2020: 93%, 2021: 93%, 2022: 93%, 2023: 93%, 2024: 92%, 2025: 89%, 2026: 89%

US filers, share of bad quarters per symbol — 10th/25th/50th/75th/90th percentile: [0.0, 0.0, 0.02, 0.13, 0.36]
US filers, share bad by month of the period end: 1: 8%, 2: 5%, 3: 8%, 4: 6%, 5: 4%, 6: 8%, 7: 7%, 8: 5%, 9: 8%, 10: 7%, 11: 6%, 12: 7%
- AAPL: 0/120 bad; last 6 lags [34.0, 34.0, 34.0, 34.0, 34.0, 38.0]; 2009 lags [26.0, 25.0, 31.0, 30.0]
- MSFT: 0/120 bad; last 6 lags [30.0, 29.0, 28.0, 29.0, 29.0, 28.0]; 2009 lags [23.0, 30.0, 23.0, 28.0]
- NVDA: 5/111 bad; last 6 lags [31.0, 24.0, 31.0, 24.0, 31.0, 45.0]; 2009 lags [47.0, 24.0, 25.0, 25.0]
- AMZN: 2/120 bad; last 6 lags [32.0, 31.0, 37.0, 30.0, 31.0, 30.0]; 2009 lags [24.0, 24.0, 23.0, 29.0]
- GOOGL: 54/99 bad; last 6 lags [24.0, 30.0, 36.0, 30.0, 23.0, 29.0]; 2009 lags [0.0, 0.0, 0.0, 0.0]
- META: 5/63 bad; last 6 lags [31.0, 30.0, 29.0, 30.0, 30.0, 22.0]; 2009 lags []
- MU: 1/120 bad; last 6 lags [36.0, 21.0, 21.0, 28.0, 36.0, 15.0]; 2009 lags [33.0, 40.0, 55.0, 40.0]
- AMD: 0/120 bad; last 6 lags [39.0, 39.0, 39.0, 39.0, 39.0, 39.0]; 2009 lags [39.0, 39.0, 39.0, 55.0]
- AVGO: 39/74 bad; last 6 lags [38.0, 46.0, 38.0, 37.0, 39.0, 45.0]; 2009 lags [0.0, 0.0, 0.0, 0.0]
- CRM: 6/95 bad; last 6 lags [35.0, 34.0, 30.0, 28.0, 27.0, 33.0]; 2009 lags [37.0, 27.0, 25.0, 25.0]
- NFLX: 1/99 bad; last 6 lags [18.0, 22.0, 23.0, 17.0, 17.0, 21.0]; 2009 lags [38.0, 31.0, 26.0, 53.0]
- TSLA: 9/75 bad; last 6 lags [24.0, 23.0, 29.0, 23.0, 23.0, 22.0]; 2009 lags [0.0, 0.0, 0.0, 0.0]
