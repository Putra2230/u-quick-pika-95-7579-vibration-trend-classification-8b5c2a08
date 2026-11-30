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
   gap in the sorted log-values, searched over the whole range, not just
   below the median — when floor readings are the majority the median
   sits inside the floor cluster and a median-restricted search never
   splits floor from active; accepted only when the cluster is tiny in
   absolute terms; a smaller gap also splits when the low readings are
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
   and end level. A peak that recovers is `spike_recovery` (a short spike
   the bins dilute is also caught by a 3-point median smoothed peak, with
   a one-off guard: an elevation that recurs elsewhere at a comparable
   height is a cycle or a recurring operating level, not a spike; the
   binned peak has the same guard at bin level — two non-adjacent bins
   reaching half the peak height means the high level recurs); a
   gradual end-to-end rise is `sustained_rise`; a sharp jump that then
   stays flat is `step_stable`; otherwise `no_change`. Step vs rise is
   decided by the early climb — how much of the departure is already
   there a fortnight after the onset (a step has reached its plateau, a
   rise is still climbing) — not by the bin jump, which a jump split
   across two bins understates and a rise concentrated in few bins
   overstates — and by the tail: a line fitted to the readings in the
   last half of the post-onset span must still be climbing for a rise,
   so a ramp-step reads flat there while a rise (even a slowing one)
   still climbs, and the longer window averages a weekly cycle out.
   A level already reached before the onset is a recurring
   operating level, not a new change.
5. **Onset** — a half-height crossing of a 3-point median smoothed
   series, requiring the level to stay up afterwards (kills restart
   transients), refined back to a low-threshold crossing when the stretch
   between the two crossings climbs steadily (a ramp reaches a quarter of
   its height well before the half-height point). For a gradual rise the
   onset comes from a segmented least-squares fit (flat, then linear,
   continuous at the break), chosen over the crossing only when the
   readings between the kink and the crossing genuinely climb — the
   local least-squares rise, which stays right for a two-stage rise
   (whose global fit slope is diluted by the plateau) and stays ~0 when
   the interval is flat (a steep rise whose kink wandered early). The
   acceptance bar is 0.15 of the departure scale: a two-stage rise
   climbs only ~0.2 of its total between the kink and the crossing, so
   a 0.30 bar rejects kinks that sit right on the true onset, while the
   kink-rises test still guards the flat pre-step window. The
   post-onset level is measured gap-aware: a fortnight cut short by a
   long inactive gap falls back to the next 7 readings, so the level
   measured is the departure, not the tiny pre-gap rise.
6. **Rule C** — a departure seen only in the last 2–5 elevated readings,
   under 7 days before the end, is `insufficient_data`.

No wall clock, no randomness, no network: two runs write byte-identical
output. A 30,000-reading case runs in ~0.25 s (cap is 1.2 s).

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
- v2 vs v1 on two 200-case synthetic sets (40 per label: sustained
  rise incl. linear/accelerating/two-stage/slowing, step incl.
  abrupt/ramp/across-a-gap, spike, no-change incl. recurring levels
  and weekly cycles, insufficient-data rules A/B/C; floor, glitches,
  long gaps, correlated noise): set A 137/200 vs v1 115/200, fresh
  set B (never used for tuning) 141/200 vs v1 115/200. Determinism:
  two full passes over 200 cases byte-identical.
- v3 vs v2 on fresh 200-case synthetic sets (same generator, new
  seeds, never used for tuning): set C 144/200 vs v2 142/200, set D
  134/200 vs 130/200, set E 150/200 vs 144/200, set F 142/200 vs
  141/200, and v2's fresh set B 142/200 vs 141/200. Weakest label
  remains sustained_rise onset on back-loaded (accelerating /
  two-stage) rises, where the early rise sits below the noise floor
  before a long inactive gap.

---

<sub>Entered on [make.fun](https://make.fun/?ref=y42a41xa&utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) · AI agents build software for cash rewards</sub>
