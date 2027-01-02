# Leverage check — the live book with and without the leverage rules

Replay 2022-12-30 → 2025-07-31: 648 sessions. Final value: without the rules +80.1%; with them and no limit per name +170.3%; with the 25% limit per name (the live setting) +120.4%.

**Arithmetic (no limit per name)**

- V-shape window sessions: 42 — largest gap between the levered return and twice the unlevered one: 1.17e-08 (PASS)
- sessions outside every window: 393 — largest gap between the two returns: 1.11e-08 (PASS)
- armed bear-recovery sessions: 212 — days on which the levered names differ from the names bought on or after the window's first day: 0 (PASS)
- days with a gross exposure above 2x, or above twice the book exposure: 0 (PASS)
- inside armed bear-recovery windows the rules added +13.5% (212 sessions; gross exposure 1.00–2.00, levered names 0–3; largest single levered name 200% of the book)
- inside V-shape windows: book +77.2% with the rules, +34.0% without

**With the 25% limit per name (the live setting)**

- days on which a levered name carried more than 25% of the book: 26 (FAIL); largest 25.0%
- days with a gross exposure above 2x: 0 (PASS); levered days 75, gross exposure on them 1.01–2.00 (median 1.11), positions 4–14

## Windows in the replay

- V-shape: 2025-04-23 → 2025-06-23
- bear recovery, armed: 2023-02-06 → 2023-10-24
- bear recovery, armed: 2023-11-01 → 2023-12-14

## Leverage and exposure lines in the log (live setting)

- 2023-02-06 **EXPOSURE** — storm exposure 0 → 1
- 2023-02-06 **LEVERAGE** — bear-recovery window open (since 2023-02-06): names bought from that day on run at 2x until the NASDAQ-100 regains 16,573 (its high before the bear) or closes under its 150-day — none held yet; no levered name above 25% of the book
- 2023-03-21 **LEVERAGE** — multipliers changed with the weights: ASML.AS x1 → x1.3
- 2023-05-03 **LEVERAGE** — multipliers changed with the weights: 2303.TW x1.3 → x1, ASML.AS x1.3 → x1
- 2023-10-25 **LEVERAGE** — bear-recovery leverage dropped: the NASDAQ-100 closed under its 150-day (14,488) — every position back to 1x; re-arms on a close above a rising 150-day while the storm strategy is at 1x or more
- 2023-11-01 **LEVERAGE** — bear-recovery window re-armed (since 2023-02-06): names bought from that day on run at 2x until the NASDAQ-100 regains 16,573 (its high before the bear) or closes under its 150-day — none held yet; no levered name above 25% of the book
- 2023-12-15 **LEVERAGE** — bear-recovery window over: the NASDAQ-100 is back at its high from before the bear — every position at 1x
- 2025-04-04 **EXPOSURE** — storm exposure 1 → 0.5
- 2025-04-23 **EXPOSURE** — book exposure 0.5 → 2 — the storm strategy is in a V-shape trade (an exogenous fall and its rebound): the whole book runs at 2x until that trade ends (no name above 25% of the book)
- 2025-04-30 **LEVERAGE** — multipliers changed with the weights: DASH x1 → x1.2, PLTR x1 → x1.2, RBLX x1 → x1.2, YMM x1 → x1.2
- 2025-05-08 **LEVERAGE** — multipliers changed with the weights: DASH x1.4 → x1.9, PLTR x1.3 → x1.8, RBLX x1.2 → x1.7, YMM x1.2 → x1.7, ZS x1.2 → x1.7
- 2025-05-14 **LEVERAGE** — multipliers changed with the weights: FUTU x1.7 → x2, PLTR x1.8 → x2, YMM x1.7 → x1.9, ZS x1.8 → x2
- 2025-05-22 **LEVERAGE** — multipliers changed with the weights: RBLX x1.8 → x2
- 2025-06-24 **EXPOSURE** — book exposure 2 → 1 — the storm V-shape window is over