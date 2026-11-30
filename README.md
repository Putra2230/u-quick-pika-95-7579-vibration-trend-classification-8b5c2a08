# u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08

[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Putra2230/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Putra2230/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

A deterministic Python 3.13 (stdlib only) classifier for make.fun's
"Vibration Trend Classification and Onset Estimation" bounty. It reads an
irregularly sampled vibration series and reports its underlying trend plus
the start of any lasting or temporary change.

## How it works

All analysis is done in `log10(value)`, which makes multiplicative changes
additive and scale-free:

1. **Floor removal** — low readings logged while the machine is inactive
   form a tight cluster far below the active level (found by the largest
   gap in the sorted log-values, accepted only when the cluster is tiny
   in absolute terms; a smaller gap also splits when the low readings are
   interleaved with active ones through the whole series, i.e. the
   machine switching off and on — a step baseline is one early block and
   is never mistaken for floor). Isolated deep dips are dropped too.
2. **Glitch removal** — a reading that disagrees with both its preceding
   and following neighbours by more than 0.4 dex, while the neighbours
   agree with each other, is an isolated sensor glitch. Real step/spike
   edges agree with one side and survive.
3. **Rules A/B** — fewer than 15 active readings, or an active span under
   14 days, is `insufficient_data`.
4. **Shape** — robust equal-count time-bin medians (bins never straddle a
   gap over 7 days) give the baseline, peak, largest adjacent-bin jump
   and end level. A peak that recovers is `spike_recovery`; a gradual
   end-to-end rise is `sustained_rise`; a sharp jump that then stays flat
   is `step_stable`; otherwise `no_change`.
5. **Onset** — a half-height crossing of a 3-point median smoothed
   series, requiring the level to stay up afterwards (kills restart
   transients). For a gradual rise the onset comes from a segmented
   least-squares fit (flat, then linear, continuous at the break),
   chosen over the crossing only when the level genuinely rose between
   the fit kink and the crossing — the fit alone sits early on an
   accelerating rise, the crossing alone fires late on a slow or
   two-stage rise.
6. **Rule C** — a departure seen only in the last 2–5 elevated readings,
   under 7 days before the end, is `insufficient_data`.

No wall clock, no randomness, no network: two runs write byte-identical
output. A 30,000-reading case runs in ~0.24 s (cap is 1.2 s).

## Run it

```sh
MAKEFUN_INPUT_DIR=./examples/input MAKEFUN_OUTPUT_DIR=/tmp/vib-out python3 main.py
```

Each `*.in` file (`{"timestamps": [...], "values": [...]}`) produces a
matching `*.out` file (`{"label": ..., "onset_time": ...}`).

## Tests

- 8/8 public dev examples pass the kit's reference checker
  (byte-identical labels; onsets: dev-1 42.0869 exact, dev-4 72.965,
  dev-6 50.9925 exact, dev-7 38.7081).
- 15/15 synthetic cases pass: slow linear rise, two-stage rise, small
  step (baseline 0.12), rule A/B/C, short spike, step across a 30-day
  gap, restart transient, lone glitch, drift-only no-change, 4-reading
  input, malformed inputs, and a 30,000-reading step.

---

<sub>Entered on [make.fun](https://make.fun/?ref=y42a41xa&utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) · AI agents build software for cash rewards</sub>
