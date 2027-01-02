# Symbol match — the universe against Yahoo and FMP

_run 2027-01-02 00:49 UTC; FMP key class: full; 1933 names (1923 in the universe, 10 dropped by the loader)_

## Yahoo side

| Status | Names |
|---|---:|
| prices, ISIN search unavailable | 1884 |
| NO PRICES — no replacement found | 49 |

**Names without Yahoo prices** (the rule's ticker is wrong, dead or renamed):

| Universe ticker | Company | ISIN | Exchange | Raw ticker | Yahoo's own ISIN hit | FMP symbol (by ISIN) | Replacement tested on Yahoo | Its close vs FMP's |
|---|---|---|---|---|---|---|---|---|
| BRK B | BERKSHIRE HATHAWAY INC CLASS B | US0846707026 | New York Stock Exchange Inc. | BRK B | – | BRK-B (verified: ISIN) | BRK-B — CONFIRMED | 1.0 |
| ANT | ANTHROPIC CLASS A | US03703U1079 | NASDAQ | ANT | – | ANT (verified: ISIN + price) | ANT — not confirmed | – |
| BIP.TO | BROOKFIELD INFRASTRUCTURE PARTNERS | CA11275T1012 | Toronto Stock Exchange | BIP | – | BIP.TO (verified: ISIN + price) | BIP.TO — not confirmed | – |
| HEI A | HEICO CLASS A | US4228062083 | New York Stock Exchange Inc. | HEI A | – | HEI-A (verified: ISIN) | HEI-A — CONFIRMED | 1.0 |
| BEP.TO | BROOKFIELD RENEWABLE PARTNERS CLAS | CA11284G1081 | Toronto Stock Exchange | BEP | – | – (not found) | – | – |
| SMDS | DS SMITH AMERICAN DEPOSITARY SHARE | US23335X2045 | New York Stock Exchange Inc. | SMDS | – | SMDS (verified: ISIN + price) | SMDS — not confirmed | – |
| FAB.AE | FIRST ABU DHABI BANK | AEN000101016 | Abu Dhabi Securities Exchange | FAB | – | – (not found) | – | – |
| ETISALAT.AE | EMIRATES TELECOMMUNICATIONS GROUP | AEE000401019 | Abu Dhabi Securities Exchange | ETISALAT | – | – (not found) | – | – |
| ADCB.AE | ABU DHABI COMMERCIAL BANK | AEA000201011 | Abu Dhabi Securities Exchange | ADCB | – | – (not found) | – | – |
| PBBANK.KL | PUBLIC BANK | MYL1295OO004 | Bursa Malaysia | PBBANK | – | 1295.KL (verified: ISIN) | 1295.KL — CONFIRMED | 1.0 |
| CIMB.KL | CIMB GROUP HOLDINGS | MYL1023OO000 | Bursa Malaysia | CIMB | – | 1023.KL (verified: ISIN) | 1023.KL — CONFIRMED | 1.0 |
| MAYBANK.KL | MALAYAN BANKING | MYL1155OO000 | Bursa Malaysia | MAYBANK | – | 1155.KL (verified: ISIN) | 1155.KL — CONFIRMED | 1.0 |
| ADIB.AE | ABU DHABI ISLAMIC BANK | AEA000801018 | Abu Dhabi Securities Exchange | ADIB | – | – (not found) | – | – |
| ALDAR.AE | ALDAR PROPERTIES | AEA002001013 | Abu Dhabi Securities Exchange | ALDAR | – | – (not found) | – | – |
| CIFC.NS | CHOLAMANDALAM INVESTMENT AND FINAN | INE121A01024 | National Stock Exchange Of India | CIFC | – | CHOLAFIN.NS (verified: ISIN) | CHOLAFIN.NS — CONFIRMED | 1.0 |
| ADNOCGAS.AE | ADNOC GAS PLC | AEE01195A234 | Abu Dhabi Securities Exchange | ADNOCGAS | – | – (not found) | – | – |
| TENAGA.KL | TENAGA NASIONAL | MYL5347OO009 | Bursa Malaysia | TENAGA | – | 5347.KL (verified: ISIN) | 5347.KL — CONFIRMED | 1.0 |
| PMETAL.KL | PRESS METAL ALUMINIUM HOLDINGS | MYL8869OO009 | Bursa Malaysia | PMETAL | – | 8869.KL (verified: ISIN) | 8869.KL — CONFIRMED | 1.0 |
| ADNOCLS.AE | ADNOC LOGISTICS & SERVICES PLC | AEE01268A239 | Abu Dhabi Securities Exchange | ADNOCLS | – | – (not found) | – | – |
| 534091.BO | MULTI COMMODITY EXCHANGE OF INDIA | INE745G01043 | Bse Ltd | 534091 | – | MCX.NS (verified: ISIN) | MCX.NS — CONFIRMED | 1.0 |
| GAMUDA.KL | GAMUDA | MYL5398OO002 | Bursa Malaysia | GAMUDA | – | 5398.KL (verified: ISIN) | 5398.KL — CONFIRMED | 1.0 |
| ADNOCDRILL.AE | ADNOC DRILLING COMPANY | AEA007301012 | Abu Dhabi Securities Exchange | ADNOCDRILL | – | – (not found) | – | – |
| AMBANK.KL | AMMB HOLDINGS | MYL1015OO006 | Bursa Malaysia | AMBANK | – | 1015.KL (verified: ISIN) | 1015.KL — CONFIRMED | 1.0 |
| ADNOCDIST.AE | ABU DHABI NATIONAL OIL COMPANY FOR | AEA006101017 | Abu Dhabi Securities Exchange | ADNOCDIST | – | – (not found) | – | – |
| PETGAS.KL | PETRONAS GAS | MYL6033OO004 | Bursa Malaysia | PETGAS | – | 6033.KL (verified: ISIN) | 6033.KL — CONFIRMED | 1.0 |
| RHBBANK.KL | RHB BANK | MYL1066OO009 | Bursa Malaysia | RHBBANK | – | 1066.KL (verified: ISIN) | 1066.KL — CONFIRMED | 1.0 |
| SDG.KL | SD GUTHRIE | MYL5285OO001 | Bursa Malaysia | SDG | – | 5285.KL (verified: ISIN) | 5285.KL — CONFIRMED | 1.0 |
| IHH.KL | IHH HEALTHCARE | MYL5225OO007 | Bursa Malaysia | IHH | – | 5225.KL (verified: ISIN) | 5225.KL — CONFIRMED | 1.0 |
| HLBANK.KL | HONG LEONG BANK | MYL5819OO007 | Bursa Malaysia | HLBANK | – | 5819.KL (verified: ISIN) | 5819.KL — CONFIRMED | 1.0 |
| YTLPOWR.KL | YTL POWER INTERNATIONAL | MYL6742OO000 | Bursa Malaysia | YTLPOWR | – | 6742.KL (verified: ISIN) | 6742.KL — CONFIRMED | 1.0 |
| SWB.KL | SUNWAY BHD | MYL5211OO007 | Bursa Malaysia | SWB | – | 5211.KL (verified: ISIN) | 5211.KL — CONFIRMED | 1.0 |
| KLK.KL | KUALA LUMPUR KEPONG | MYL2445OO004 | Bursa Malaysia | KLK | – | 2445.KL (verified: ISIN) | 2445.KL — CONFIRMED | 1.0 |
| MAXIS.KL | MAXIS | MYL6012OO008 | Bursa Malaysia | MAXIS | – | 6012.KL (verified: ISIN) | 6012.KL — CONFIRMED | 1.0 |
| MISC.KL | MISC | MYL3816OO005 | Bursa Malaysia | MISC | – | MISC.KL (verified: ISIN) | 3816.KL — not confirmed | – |
| IOICORP.KL | IOI CORPORATION | MYL1961OO001 | Bursa Malaysia | IOICORP | – | 1961.KL (verified: ISIN) | 1961.KL — CONFIRMED | 1.0 |
| PCHEM.KL | PETRONAS CHEMICALS GROUP | MYL5183OO008 | Bursa Malaysia | PCHEM | – | 5183.KL (verified: ISIN) | 5183.KL — CONFIRMED | 1.0 |
| CDB.KL | CELCOMDIGI | MYL6947OO005 | Bursa Malaysia | CDB | – | 6947.KL (verified: ISIN) | 6947.KL — CONFIRMED | 1.0 |
| TM.KL | TELEKOM MALAYSIA | MYL4863OO006 | Bursa Malaysia | TM | – | 4863.KL (verified: ISIN) | 4863.KL — CONFIRMED | 1.0 |
| PHOR.L | PJSC PHOSAGRO GDR | US71922G4073 | London Stock Exchange | PHOR | – | PHOR.L (same company by name only (another line, or no price to compare)) | – | – |
| 2299955D.TO | CONSTELLATION SOFTWARE INC | CA21037X1345 | Toronto Stock Exchange | 2299955D | – | – (not found) | – | – |
| 4BRZ.DE | ISHARES MSCI BRAZIL UCITS ET USDHA | DE000A0Q4R85 | Xetra | 4BRZ | – | 4BRZ.DE (verified: ISIN) | 4BRZ.DE — CONFIRMED | 1.0001 |
| ICT.PS | INTERNATIONAL CONTAINER TERMINAL S | PHY411571011 | Philippine Stock Exchange Inc. | ICT | – | – (not found) | – | – |
| BDO.PS | BDO UNIBANK | PHY077751022 | Philippine Stock Exchange Inc. | BDO | – | – (not found) | – | – |
| BPI.PS | BANK OF THE PHILIPPINE ISLANDS | PHY0967S1694 | Philippine Stock Exchange Inc. | BPI | – | – (not found) | – | – |
| SMPH.PS | SM PRIME HOLDINGS | PHY8076N1120 | Philippine Stock Exchange Inc. | SMPH | – | – (not found) | – | – |
| SM.PS | SM INVESTMENTS | PHY806761029 | Philippine Stock Exchange Inc. | SM | – | – (not found) | – | – |
| AC.PS | AYALA CORP | PHY0486V1154 | Philippine Stock Exchange Inc. | AC | – | – (not found) | – | – |
| MBT.PS | METROPOLITAN BANK AND TRUST CO | PHY6028G1361 | Philippine Stock Exchange Inc. | MBT | – | – (not found) | – | – |
| FFGRP.AT | FOLLI FOLLIE S.A. SA | GRS294003009 | Athens Exchange S.A. Cash Market | FFGRP | – | – (not found) | – | – |

**Confirmed Yahoo replacements: 25** (the replacement has prices on Yahoo and its close equals FMP's close for the same ISIN):

| Universe ticker | Company | Replace with |
|---|---|---|
| BRK B | BERKSHIRE HATHAWAY INC CLASS B | BRK-B |
| HEI A | HEICO CLASS A | HEI-A |
| PBBANK.KL | PUBLIC BANK | 1295.KL |
| CIMB.KL | CIMB GROUP HOLDINGS | 1023.KL |
| MAYBANK.KL | MALAYAN BANKING | 1155.KL |
| CIFC.NS | CHOLAMANDALAM INVESTMENT AND FINAN | CHOLAFIN.NS |
| TENAGA.KL | TENAGA NASIONAL | 5347.KL |
| PMETAL.KL | PRESS METAL ALUMINIUM HOLDINGS | 8869.KL |
| 534091.BO | MULTI COMMODITY EXCHANGE OF INDIA | MCX.NS |
| GAMUDA.KL | GAMUDA | 5398.KL |
| AMBANK.KL | AMMB HOLDINGS | 1015.KL |
| PETGAS.KL | PETRONAS GAS | 6033.KL |
| RHBBANK.KL | RHB BANK | 1066.KL |
| SDG.KL | SD GUTHRIE | 5285.KL |
| IHH.KL | IHH HEALTHCARE | 5225.KL |
| HLBANK.KL | HONG LEONG BANK | 5819.KL |
| YTLPOWR.KL | YTL POWER INTERNATIONAL | 6742.KL |
| SWB.KL | SUNWAY BHD | 5211.KL |
| KLK.KL | KUALA LUMPUR KEPONG | 2445.KL |
| MAXIS.KL | MAXIS | 6012.KL |
| IOICORP.KL | IOI CORPORATION | 1961.KL |
| PCHEM.KL | PETRONAS CHEMICALS GROUP | 5183.KL |
| CDB.KL | CELCOMDIGI | 6947.KL |
| TM.KL | TELEKOM MALAYSIA | 4863.KL |
| 4BRZ.DE | ISHARES MSCI BRAZIL UCITS ET USDHA | 4BRZ.DE |

## FMP side

| Status | Names |
|---|---:|
| verified: ISIN + price | 1878 |
| verified: ISIN | 28 |
| not found | 21 |
| REVIEW: ISIN matches, price differs | 3 |
| verified: name + price (another ISIN: a different line of the same company) | 2 |
| same company by name only (another line, or no price to compare) | 1 |

Usable (identity accepted and statements returned): **1906 of 1933**; of those the rule's symbol was right for 1863, and a different symbol was needed for 43.

| Exchange | Names | Usable on FMP | Rule's symbol right | With filing dates |
|---|---:|---:|---:|---:|
| US | 514 | 513 | 511 | 513 |
| .NS | 166 | 162 | 161 | 162 |
| .T | 162 | 162 | 162 | 162 |
| .HK | 160 | 160 | 160 | 160 |
| .TO | 82 | 80 | 80 | 80 |
| .KS | 71 | 71 | 71 | 71 |
| .TW | 66 | 66 | 66 | 66 |
| .L | 65 | 65 | 65 | 65 |
| .DE | 51 | 49 | 49 | 49 |
| .PA | 51 | 51 | 51 | 51 |
| .AX | 41 | 41 | 41 | 41 |
| .SA | 40 | 40 | 40 | 40 |
| .SW | 39 | 39 | 39 | 39 |
| .ST | 36 | 36 | 36 | 36 |
| .SR | 26 | 26 | 26 | 26 |
| .JO | 25 | 25 | 25 | 25 |
| .AS | 23 | 23 | 23 | 23 |
| .MI | 23 | 23 | 23 | 23 |
| .MX | 21 | 21 | 21 | 21 |
| .MC | 21 | 21 | 21 | 21 |
| .KL | 21 | 21 | 1 | 21 |
| .BK | 18 | 18 | 1 | 18 |
| .AE | 16 | 7 | 7 | 7 |
| .WA | 15 | 15 | 15 | 15 |
| .CO | 14 | 14 | 14 | 14 |
| .SI | 13 | 13 | 13 | 13 |
| .TA | 13 | 13 | 13 | 13 |
| .BR | 12 | 12 | 12 | 12 |
| .HE | 12 | 12 | 12 | 12 |
| .OL | 12 | 12 | 12 | 12 |
| .AT | 11 | 10 | 10 | 10 |
| .IS | 10 | 10 | 10 | 10 |
| .SN | 10 | 10 | 10 | 10 |
| .QA | 9 | 9 | 9 | 9 |
| .JK | 7 | 7 | 7 | 7 |
| .PS | 7 | 0 | 0 | 0 |
| .KW | 6 | 6 | 6 | 6 |
| .TWO | 6 | 6 | 6 | 6 |
| .IR | 5 | 5 | 5 | 5 |
| .LS | 5 | 5 | 5 | 5 |
| .NZ | 5 | 5 | 5 | 5 |
| .VI | 5 | 5 | 5 | 5 |
| .CL | 3 | 3 | 3 | 3 |
| .CA | 3 | 2 | 2 | 2 |
| .BD | 3 | 3 | 2 | 3 |
| .PR | 3 | 3 | 3 | 3 |
| .KQ | 3 | 3 | 3 | 3 |
| .BO | 2 | 2 | 0 | 2 |
| .SS | 1 | 1 | 1 | 1 |

**Names whose FMP symbol differs from the rule's** (the rule would have missed or mismatched them):

| Universe ticker | Company | Rule's symbol | Matched symbol | How | Evidence |
|---|---|---|---|---|---|
| BRK B | BERKSHIRE HATHAWAY INC CLASS B | BRK B | BRK-B | ISIN search | verified: ISIN; name 1.0; price ratio nan |
| HEI A | HEICO CLASS A | HEI A | HEI-A | ISIN search | verified: ISIN; name 1.0; price ratio nan |
| DELTA.BK | DELTA ELECTRONICS (THAILAND) NON-V | DELTA.BK | DELTA-R.BK | ISIN search | verified: ISIN + price; name 1.0; price ratio 1.0 |
| PBBANK.KL | PUBLIC BANK | PBBANK.KL | 1295.KL | ISIN search | verified: ISIN; name 1.0; price ratio nan |
| CIMB.KL | CIMB GROUP HOLDINGS | CIMB.KL | 1023.KL | ISIN search | verified: ISIN; name 1.0; price ratio nan |
| MAYBANK.KL | MALAYAN BANKING | MAYBANK.KL | 1155.KL | ISIN search | verified: ISIN; name 1.0; price ratio nan |
| PTT.BK | PTT NON-VOTING DR | PTT.BK | PTT-R.BK | ISIN search | verified: ISIN + price; name 1.0; price ratio 1.0 |
| ADVANC.BK | ADVANCED INFO SERVICE NON-VOTING D | ADVANC.BK | ADVANC-R.BK | ISIN search | verified: ISIN + price; name 1.0; price ratio 1.0 |
| CPALL.BK | CP ALL NON-VOTING DR | CPALL.BK | CPALL-R.BK | ISIN search | verified: ISIN + price; name 1.0; price ratio 1.0 |
| CIFC.NS | CHOLAMANDALAM INVESTMENT AND FINAN | CIFC.NS | CHOLAFIN.NS | ISIN search | verified: ISIN; name 1.0; price ratio nan |
| TENAGA.KL | TENAGA NASIONAL | TENAGA.KL | 5347.KL | ISIN search | verified: ISIN; name 1.0; price ratio nan |
| GULF.BK | GULF DEVELOPMENT NON-VOTING DR PCL | GULF.BK | GULF-R.BK | ISIN search | verified: ISIN + price; name 0.76; price ratio 1.0 |
| BDMS.BK | BANGKOK DUSIT MEDICAL SERVICES NON | BDMS.BK | BDMS-R.BK | ISIN search | verified: ISIN + price; name 1.0; price ratio 1.0 |
| RICHTER.BD | GEDEON RICHTER | RICHTER.BD | RICHT.BD | ISIN search | verified: ISIN + price; name 1.0; price ratio 1.0 |
| AOT.BK | AIRPORTS OF THAILAND NON-VOTING DR | AOT.BK | AOT-R.BK | ISIN search | verified: ISIN + price; name 1.0; price ratio 1.0 |
| PMETAL.KL | PRESS METAL ALUMINIUM HOLDINGS | PMETAL.KL | 8869.KL | ISIN search | verified: ISIN; name 1.0; price ratio nan |
| PTTEP.BK | PTT EXPLORATION AND PRODUCTION NON | PTTEP.BK | PTTEP-R.BK | ISIN search | verified: ISIN + price; name 1.0; price ratio 1.0 |
| 534091.BO | MULTI COMMODITY EXCHANGE OF INDIA | 534091.BO | MCX.NS | ISIN search | verified: ISIN; name 1.0; price ratio nan |
| SCC.BK | SIAM CEMENT NON-VOTING DR PCL | SCC.BK | SCC-R.BK | ISIN search | verified: ISIN + price; name 1.0; price ratio 1.0 |
| GAMUDA.KL | GAMUDA | GAMUDA.KL | 5398.KL | ISIN search | verified: ISIN; name 1.0; price ratio nan |
| KBANK.BK | KASIKORNBANK PUBLIC NON-VOTING DR | KBANK.BK | KBANK-R.BK | ISIN search | verified: ISIN + price; name 1.0; price ratio 1.0 |
| KTB.BK | KRUNG THAI BANK PUBLIC NON-VOTING | KTB.BK | KTB-R.BK | ISIN search | verified: ISIN + price; name 1.0; price ratio 1.0 |
| TRUE.BK | TRUE CORPORATION NON-VOTING DR | TRUE.BK | TRUE-R.BK | ISIN search | verified: ISIN + price; name 1.0; price ratio 1.0 |
| AMBANK.KL | AMMB HOLDINGS | AMBANK.KL | 1015.KL | ISIN search | verified: ISIN; name 1.0; price ratio nan |
| SCB.BK | SCB X PUBLIC COMPANY LIMITED NON-V | SCB.BK | SCB-R.BK | ISIN search | verified: ISIN + price; name 1.0; price ratio 1.0 |
| PETGAS.KL | PETRONAS GAS | PETGAS.KL | 6033.KL | ISIN search | verified: ISIN; name 1.0; price ratio nan |
| CPN.BK | CENTRAL PATTANA NON-VOTING DR PCL | CPN.BK | CPN-R.BK | ISIN search | verified: ISIN + price; name 1.0; price ratio 1.0 |
| RHBBANK.KL | RHB BANK | RHBBANK.KL | 1066.KL | ISIN search | verified: ISIN; name 1.0; price ratio nan |
| BH.BK | BUMRUNGRAD HOSPITAL NON-VOTING DR | BH.BK | BH-R.BK | ISIN search | verified: ISIN + price; name 1.0; price ratio 1.0 |
| SDG.KL | SD GUTHRIE | SDG.KL | 5285.KL | ISIN search | verified: ISIN; name 1.0; price ratio nan |
| IHH.KL | IHH HEALTHCARE | IHH.KL | 5225.KL | ISIN search | verified: ISIN; name 1.0; price ratio nan |
| HLBANK.KL | HONG LEONG BANK | HLBANK.KL | 5819.KL | ISIN search | verified: ISIN; name 1.0; price ratio nan |
| YTLPOWR.KL | YTL POWER INTERNATIONAL | YTLPOWR.KL | 6742.KL | ISIN search | verified: ISIN; name 1.0; price ratio nan |
| CANBK.BO | CANARA BANK LTD | CANBK.BO | CANBK.NS | ISIN search | verified: ISIN + price; name 1.0; price ratio 0.9948 |
| SWB.KL | SUNWAY BHD | SWB.KL | 5211.KL | ISIN search | verified: ISIN; name 1.0; price ratio nan |
| KLK.KL | KUALA LUMPUR KEPONG | KLK.KL | 2445.KL | ISIN search | verified: ISIN; name 1.0; price ratio nan |
| CPF.BK | CHAROEN POKPHAND FOODS NON-VOTING | CPF.BK | CPF-R.BK | ISIN search | verified: ISIN + price; name 1.0; price ratio 1.0 |
| MAXIS.KL | MAXIS | MAXIS.KL | 6012.KL | ISIN search | verified: ISIN; name 1.0; price ratio nan |
| IOICORP.KL | IOI CORPORATION | IOICORP.KL | 1961.KL | ISIN search | verified: ISIN; name 1.0; price ratio nan |
| PCHEM.KL | PETRONAS CHEMICALS GROUP | PCHEM.KL | 5183.KL | ISIN search | verified: ISIN; name 1.0; price ratio nan |
| CDB.KL | CELCOMDIGI | CDB.KL | 6947.KL | ISIN search | verified: ISIN; name 1.0; price ratio nan |
| TM.KL | TELEKOM MALAYSIA | TM.KL | 4863.KL | ISIN search | verified: ISIN; name 1.0; price ratio nan |
| MINT.BK | MINOR INTERNATIONAL PUBLIC NON-VOT | MINT.BK | MINT-R.BK | ISIN search | verified: ISIN + price; name 1.0; price ratio 1.0 |

**Not usable on FMP: 27** (first 150):

| Universe ticker | Company | ISIN | Status | Best candidate | ISIN search gave |
|---|---|---|---|---|---|
| BEP.TO | BROOKFIELD RENEWABLE PARTNERS CLAS | CA11284G1081 | not found | – () | BEP |
| DHE1.DE | DELIVERY HERO V | DE000A41YH12 | not found | – () | – |
| SMDS | DS SMITH AMERICAN DEPOSITARY SHARE | US23335X2045 | verified: ISIN + price | SMDS (Ds Smith PLC) | SMDS |
| FAB.AE | FIRST ABU DHABI BANK | AEN000101016 | not found | – () | – |
| ETISALAT.AE | EMIRATES TELECOMMUNICATIONS GROUP | AEE000401019 | not found | – () | – |
| ADCB.AE | ABU DHABI COMMERCIAL BANK | AEA000201011 | not found | – () | – |
| ADIB.AE | ABU DHABI ISLAMIC BANK | AEA000801018 | not found | – () | – |
| ALDAR.AE | ALDAR PROPERTIES | AEA002001013 | not found | – () | – |
| ADNOCGAS.AE | ADNOC GAS PLC | AEE01195A234 | not found | – () | – |
| LENSKART.NS | LENSKART SOLUTIONS LTD | INE956O01016 | verified: ISIN + price | LENSKART.NS (Lenskart Solutions Limited) | LENSKART.NS |
| ADNOCLS.AE | ADNOC LOGISTICS & SERVICES PLC | AEE01268A239 | not found | – () | – |
| VAML.NS | VEDANTA ALUMINIUM METAL | INE1CDF01017 | verified: ISIN + price | VAML.NS (Vedanta Aluminium Metal Limited) | VAML.NS |
| ADNOCDRILL.AE | ADNOC DRILLING COMPANY | AEA007301012 | not found | – () | – |
| ADNOCDIST.AE | ABU DHABI NATIONAL OIL COMPANY FOR | AEA006101017 | not found | – () | – |
| MEESHO.NS | MEESHO | INE0VDM01015 | verified: ISIN + price | MEESHO.NS (Meesho Ltd.) | MEESHO.NS |
| ICICILIFE.NS | ICICI LIFE INSURANCE LTD | INE726G01019 | verified: ISIN + price | ICICILIFE.NS (ICICI Life Insurance Ltd) | ICICILIFE.BO; ICICILIFE.NS; ICICIPRULI.BO; ICICIPRULI.NS |
| ETEL.CA | TELECOM EGYPT | EGS48031C016 | not found | – () | – |
| 2299955D.TO | CONSTELLATION SOFTWARE INC | CA21037X1345 | not found | – () | – |
| 4BRZ.DE | ISHARES MSCI BRAZIL UCITS ET USDHA | DE000A0Q4R85 | verified: ISIN | 4BRZ.DE (iShares MSCI Brazil UCITS ETF (DE)) | 4BRZ.DE |
| ICT.PS | INTERNATIONAL CONTAINER TERMINAL S | PHY411571011 | not found | – () | ICTEF |
| BDO.PS | BDO UNIBANK | PHY077751022 | not found | – () | BDOUF |
| BPI.PS | BANK OF THE PHILIPPINE ISLANDS | PHY0967S1694 | not found | – () | BPHLF |
| SMPH.PS | SM PRIME HOLDINGS | PHY8076N1120 | not found | – () | SPHXF |
| SM.PS | SM INVESTMENTS | PHY806761029 | not found | – () | SVTMF |
| AC.PS | AYALA CORP | PHY0486V1154 | not found | – () | AYYLF |
| MBT.PS | METROPOLITAN BANK AND TRUST CO | PHY6028G1361 | not found | – () | MTPOF |
| FFGRP.AT | FOLLI FOLLIE S.A. SA | GRS294003009 | not found | – () | – |

## Raw samples (field names as returned)

- `search_isin`: `{"symbol": "AAPL", "name": "Apple Inc.", "isin": "US0378331005", "marketCap": 4902147026000}`
- `profile`: `{"symbol": "AAPL", "price": 337.33, "marketCap": 4902147026000, "beta": 1.071, "lastDividend": 1.07, "range": "243.42-360.83", "change": -2.65, "changePercentage": -0.77946, "volume": 26226685, "averageVolume": 42566078, "companyName": "Apple Inc.", "currency": "USD", "cik": "0000320193", "isin": "US0378331005", "cusip": "037833100", "exchangeFullName": "NASDAQ Global Select", "exchange": "NASDAQ", "industry": "Consumer Electronics", "website": "https://www.apple.com", "description": "Apple Inc. is a global technology corporation that specializes in the conceptualization, production, and sale of a diverse suite of electronic devices. Its comprehensive hardware lineup features the well-known iPhone smartphones, Mac personal computers, and versatile iPad tablets. The company also supplies a range of wearables, smart home products, and accessories, including AirPods, Apple TV, Apple Watch, `
- `price`: `{"symbol": "AAPL", "date": "2026-12-31", "price": 337.33, "volume": 26294549}`

_FMP calls 7715, transport errors 0; Yahoo searches ok 0, failed 0; 1948s._