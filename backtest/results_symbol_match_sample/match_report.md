# Symbol match — the universe against Yahoo and FMP

_run 2027-01-02 00:13 UTC; FMP key class: full; 228 names (223 in the universe, 5 dropped by the loader); SAMPLE of 5 per exchange_

## Yahoo side

| Status | Names |
|---|---:|
| prices, ISIN search unavailable | 215 |
| NO PRICES — no replacement found | 13 |

**Names without Yahoo prices** (the rule's ticker is wrong, dead or renamed):

| Universe ticker | Company | ISIN | Exchange | Raw ticker | Yahoo's own ISIN hit | FMP symbol (by ISIN) | Replacement tested on Yahoo | Its close vs FMP's |
|---|---|---|---|---|---|---|---|---|
| FAB.AE | FIRST ABU DHABI BANK | AEN000101016 | Abu Dhabi Securities Exchange | FAB | – | – (not found) | – | – |
| ADNOCDRILL.AE | ADNOC DRILLING COMPANY | AEA007301012 | Abu Dhabi Securities Exchange | ADNOCDRILL | – | – (not found) | – | – |
| 534091.BO | MULTI COMMODITY EXCHANGE OF INDIA | INE745G01043 | Bse Ltd | 534091 | – | MCX.NS (verified: ISIN) | MCX.NS — CONFIRMED | 1.0 |
| PBBANK.KL | PUBLIC BANK | MYL1295OO004 | Bursa Malaysia | PBBANK | – | 1295.KL (verified: ISIN) | 1295.KL — CONFIRMED | 1.0 |
| PMETAL.KL | PRESS METAL ALUMINIUM HOLDINGS | MYL8869OO009 | Bursa Malaysia | PMETAL | – | 8869.KL (verified: ISIN) | 8869.KL — CONFIRMED | 1.0 |
| RHBBANK.KL | RHB BANK | MYL1066OO009 | Bursa Malaysia | RHBBANK | – | 1066.KL (verified: ISIN) | 1066.KL — CONFIRMED | 1.0 |
| YTLPOWR.KL | YTL POWER INTERNATIONAL | MYL6742OO000 | Bursa Malaysia | YTLPOWR | – | 6742.KL (verified: ISIN) | 6742.KL — CONFIRMED | 1.0 |
| MISC.KL | MISC | MYL3816OO005 | Bursa Malaysia | MISC | – | MISC.KL (verified: ISIN) | – | – |
| ICT.PS | INTERNATIONAL CONTAINER TERMINAL S | PHY411571011 | Philippine Stock Exchange Inc. | ICT | – | – (not found) | – | – |
| BDO.PS | BDO UNIBANK | PHY077751022 | Philippine Stock Exchange Inc. | BDO | – | – (not found) | – | – |
| BPI.PS | BANK OF THE PHILIPPINE ISLANDS | PHY0967S1694 | Philippine Stock Exchange Inc. | BPI | – | – (not found) | – | – |
| SMPH.PS | SM PRIME HOLDINGS | PHY8076N1120 | Philippine Stock Exchange Inc. | SMPH | – | – (not found) | – | – |
| SM.PS | SM INVESTMENTS | PHY806761029 | Philippine Stock Exchange Inc. | SM | – | – (not found) | – | – |

## FMP side

| Status | Names |
|---|---:|
| verified: ISIN + price | 212 |
| not found | 8 |
| verified: ISIN | 8 |

Usable (identity accepted and statements returned): **220 of 228**; of those the rule's symbol was right for 208, and a different symbol was needed for 12.

| Exchange | Names | Usable on FMP | Rule's symbol right | With filing dates |
|---|---:|---:|---:|---:|
| .AE | 5 | 3 | 3 | 3 |
| .AS | 5 | 5 | 5 | 5 |
| .AT | 5 | 5 | 5 | 5 |
| .AX | 5 | 5 | 5 | 5 |
| .BK | 5 | 5 | 0 | 5 |
| .BR | 5 | 5 | 5 | 5 |
| .HE | 5 | 5 | 5 | 5 |
| .DE | 5 | 5 | 5 | 5 |
| .CO | 5 | 5 | 5 | 5 |
| .IS | 5 | 5 | 5 | 5 |
| .IR | 5 | 5 | 5 | 5 |
| .JK | 5 | 5 | 5 | 5 |
| .HK | 5 | 5 | 5 | 5 |
| .KW | 5 | 5 | 5 | 5 |
| .KS | 5 | 5 | 5 | 5 |
| .KL | 5 | 5 | 1 | 5 |
| .JO | 5 | 5 | 5 | 5 |
| .TWO | 5 | 5 | 5 | 5 |
| .TA | 5 | 5 | 5 | 5 |
| .SI | 5 | 5 | 5 | 5 |
| .SN | 5 | 5 | 5 | 5 |
| .LS | 5 | 5 | 5 | 5 |
| .L | 5 | 5 | 5 | 5 |
| .MC | 5 | 5 | 5 | 5 |
| .MI | 5 | 5 | 5 | 5 |
| .OL | 5 | 5 | 5 | 5 |
| .MX | 5 | 5 | 5 | 5 |
| .NS | 5 | 5 | 5 | 5 |
| .NZ | 5 | 5 | 5 | 5 |
| .PS | 5 | 0 | 0 | 0 |
| .PA | 5 | 5 | 5 | 5 |
| .SA | 5 | 5 | 5 | 5 |
| .QA | 5 | 5 | 5 | 5 |
| .VI | 5 | 5 | 5 | 5 |
| US | 5 | 5 | 5 | 5 |
| .TO | 5 | 5 | 5 | 5 |
| .TW | 5 | 5 | 5 | 5 |
| .SR | 5 | 5 | 5 | 5 |
| .ST | 5 | 5 | 5 | 5 |
| .SW | 5 | 5 | 5 | 5 |
| .T | 5 | 5 | 5 | 5 |
| .WA | 5 | 5 | 5 | 5 |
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
| RICHTER.BD | GEDEON RICHTER | RICHTER.BD | RICHT.BD | ISIN search | verified: ISIN + price; name 1.0; price ratio 1.0 |
| DELTA.BK | DELTA ELECTRONICS (THAILAND) NON-V | DELTA.BK | DELTA-R.BK | ISIN search | verified: ISIN + price; name 1.0; price ratio 1.0 |
| CPALL.BK | CP ALL NON-VOTING DR | CPALL.BK | CPALL-R.BK | ISIN search | verified: ISIN + price; name 1.0; price ratio 1.0 |
| AOT.BK | AIRPORTS OF THAILAND NON-VOTING DR | AOT.BK | AOT-R.BK | ISIN search | verified: ISIN + price; name 1.0; price ratio 1.0 |
| KBANK.BK | KASIKORNBANK PUBLIC NON-VOTING DR | KBANK.BK | KBANK-R.BK | ISIN search | verified: ISIN + price; name 1.0; price ratio 1.0 |
| SCB.BK | SCB X PUBLIC COMPANY LIMITED NON-V | SCB.BK | SCB-R.BK | ISIN search | verified: ISIN + price; name 1.0; price ratio 1.0 |
| 534091.BO | MULTI COMMODITY EXCHANGE OF INDIA | 534091.BO | MCX.NS | ISIN search | verified: ISIN; name 1.0; price ratio nan |
| CANBK.BO | CANARA BANK LTD | CANBK.BO | CANBK.NS | ISIN search | verified: ISIN + price; name 1.0; price ratio 0.9948 |
| PBBANK.KL | PUBLIC BANK | PBBANK.KL | 1295.KL | ISIN search | verified: ISIN; name 1.0; price ratio nan |
| PMETAL.KL | PRESS METAL ALUMINIUM HOLDINGS | PMETAL.KL | 8869.KL | ISIN search | verified: ISIN; name 1.0; price ratio nan |
| RHBBANK.KL | RHB BANK | RHBBANK.KL | 1066.KL | ISIN search | verified: ISIN; name 1.0; price ratio nan |
| YTLPOWR.KL | YTL POWER INTERNATIONAL | YTLPOWR.KL | 6742.KL | ISIN search | verified: ISIN; name 1.0; price ratio nan |

**Not usable on FMP: 8** (first 150):

| Universe ticker | Company | ISIN | Status | Best candidate | ISIN search gave |
|---|---|---|---|---|---|
| FAB.AE | FIRST ABU DHABI BANK | AEN000101016 | not found | – () | – |
| ADNOCDRILL.AE | ADNOC DRILLING COMPANY | AEA007301012 | not found | – () | – |
| ETEL.CA | TELECOM EGYPT | EGS48031C016 | not found | – () | – |
| ICT.PS | INTERNATIONAL CONTAINER TERMINAL S | PHY411571011 | not found | – () | ICTEF |
| BDO.PS | BDO UNIBANK | PHY077751022 | not found | – () | BDOUF |
| BPI.PS | BANK OF THE PHILIPPINE ISLANDS | PHY0967S1694 | not found | – () | BPHLF |
| SMPH.PS | SM PRIME HOLDINGS | PHY8076N1120 | not found | – () | SPHXF |
| SM.PS | SM INVESTMENTS | PHY806761029 | not found | – () | SVTMF |

## Raw samples (field names as returned)

- `search_isin`: `{"symbol": "EMIRATESNBD.AE", "name": "Emirates NBD Bank PJSC", "isin": "AEE000801010", "marketCap": 245084012216}`
- `profile`: `{"symbol": "EMIRATESNBD.AE", "price": 38.8, "marketCap": 245084012216, "beta": 0.435, "lastDividend": 1, "range": "25.65-39.48", "change": 0.3, "changePercentage": 0.77922, "volume": 1791258, "averageVolume": 2563833, "companyName": "Emirates NBD Bank PJSC", "currency": "AED", "cik": null, "isin": "AEE000801010", "cusip": null, "exchangeFullName": "Dubai Financial Market", "exchange": "DFM", "industry": "Banks - Regional", "website": "https://www.emiratesnbd.com", "description": "Emirates NBD Bank PJSC, founded in Dubai, UAE, in 1963, and operating as a subsidiary of the Investment Corporation of Dubai, delivers a wide array of banking and financial services. These include corporate, institutional, retail, treasury, and Islamic banking across its various entities. For government and corporate customers, the bank supplies current and savings accounts, customer deposits, overdraft faciliti`
- `price`: `{"symbol": "EMIRATESNBD.AE", "date": "2026-12-31", "price": 38.8, "volume": 1791258}`

_FMP calls 900, transport errors 0; Yahoo searches ok 0, failed 8; 189s._