# Leverage check — the live book with and without the leverage rules

Replay 2022-12-30 → 2025-07-31: 648 sessions; final value with the rules +170.3%, without +80.1%.

- V-shape window sessions: 42 — largest gap between the levered return and twice the unlevered one: 1.17e-08 (PASS)
- sessions outside every window: 393 — largest gap between the two returns: 1.11e-08 (PASS)
- armed bear-recovery sessions: 212 — days on which the names at 2x differ from the names bought on or after the window's first day: 0 (PASS)
- days with a gross exposure above 2x, or above twice the book exposure: 0 (PASS)
- inside armed bear-recovery windows the rules added +13.5% (212 sessions; gross exposure 1.00–2.00, names at 2x 0–3)
- inside V-shape windows: book +77.2% with the rules, +34.0% without

## Windows in the replay

- V-shape: 2025-04-23 → 2025-06-23
- bear recovery, armed: 2023-02-06 → 2023-10-24
- bear recovery, armed: 2023-11-01 → 2023-12-14

## Leverage and exposure lines in the log

- 2023-02-06 **EXPOSURE** — storm exposure 0 → 1
- 2023-02-06 **LEVERAGE** — bear-recovery window open (since 2023-02-06): names bought from that day on run at 2x until the NASDAQ-100 regains 16,573 (its high before the bear) or closes under its 150-day — none held yet
- 2023-10-25 **LEVERAGE** — bear-recovery leverage dropped: the NASDAQ-100 closed under its 150-day (14,488) — every position back to 1x; re-arms on a close above a rising 150-day while the storm strategy is at 1x or more
- 2023-11-01 **LEVERAGE** — bear-recovery window re-armed (since 2023-02-06): names bought from that day on run at 2x until the NASDAQ-100 regains 16,573 (its high before the bear) or closes under its 150-day — at 2x now: NVDA
- 2023-12-15 **LEVERAGE** — bear-recovery window over: the NASDAQ-100 is back at its high from before the bear — every position at 1x
- 2025-04-04 **EXPOSURE** — storm exposure 1 → 0.5
- 2025-04-23 **EXPOSURE** — book exposure 0.5 → 2 — the storm strategy is in a V-shape trade (an exogenous fall and its rebound): the whole book runs at 2x until that trade ends
- 2025-06-24 **EXPOSURE** — book exposure 2 → 1 — the storm V-shape window is over