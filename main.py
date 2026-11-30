#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Entry for make.fun bounty
"Vibration Trend Classification and Onset Estimation"
(u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08).

Reads every ``*.in`` file in MAKEFUN_INPUT_DIR (default ``/input``) and writes
a matching ``*.out`` file in MAKEFUN_OUTPUT_DIR (default ``/output``).
Each input is one JSON line: {"timestamps": [...days...], "values": [...]}.
Each output is one JSON line: {"label": ..., "onset_time": ...}.

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data.  For a change, onset_time is the estimated start of the
departure (finite, inside the input time range); otherwise null.

Method (all analysis in log10(value), which makes multiplicative changes
additive and scale-free):
  1. Split off low "floor" readings logged while the machine is inactive
     (a tight cluster far below the active level, found by the largest gap
     in the sorted log-values), plus isolated deep dips.
  2. Drop isolated sensor glitches: a reading that disagrees with both its
     preceding and following neighbours by > 0.4 dex, while the neighbours
     agree with each other.
  3. Rules A/B (on active readings, glitches counted): < 15 active readings,
     or active span < 14 days -> insufficient_data.
  4. Equal-count time bins (robust medians) give the baseline, the peak,
     the largest adjacent-bin jump and the end level.  A spike is a peak
     that recovers (the binned peak has a recurring-level guard: two
     non-adjacent bins at half the peak height mean the high level
     recurs); a gradual end-to-end rise is sustained_rise; a sharp
     jump that then stays flat is step_stable; otherwise no_change.
     Step vs rise is decided by the early climb and by the tail: a line
     fitted to the last half of the post-onset span must still be
     climbing for a rise, so a ramp-step reads flat there.
  5. Onset is refined by a half-height crossing of a 3-point median
     smoothed series, requiring the departure to stay elevated afterwards
     (kills restart transients) and to meet the confirmation counts.
     For a gradual rise the segmented fit is chosen over the crossing
     when the local rise between the kink and the crossing reaches
     0.15 of the departure scale (a two-stage rise climbs only ~0.2
     of its total there) and the kink genuinely rises.
  6. Rule C: a departure seen only in the last 2-5 elevated readings,
     less than 7 days before the end, is insufficient_data.

Stdlib only, deterministic (no wall clock, no randomness, no network),
O(n log n).  Any unparseable input still yields a valid
{"label": "insufficient_data", "onset_time": null} answer.
"""

import bisect
import json
import math
import os
import sys
from statistics import median

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)

# --- tunables (dex = log10 units) -------------------------------------------
FLOOR_GAP_DEX = 0.20        # gap that separates the floor cluster
FLOOR_GAP_SMALL = 0.15      # smaller gap: floor only if interleaved
FLOOR_MAX_ABS = 0.15        # floor readings are tiny in absolute terms
FLOOR_RATIO = 0.05          # an isolated dip below 5% of the active median
GLITCH_DEX = 0.40           # a glitch disagrees with both sides by this much
GLITCH_WINDOW = 3           # neighbours on each side for the glitch test
MIN_ACTIVE = 15             # rule A
MIN_ACTIVE_SPAN = 14.0      # rule B (days)
MIN_PRE_COUNT = 6           # confirmed change: readings before onset
MIN_PRE_SPAN = 10.0         # confirmed change: days before onset
MIN_POST_COUNT = 7          # confirmed change: readings at/after onset
MIN_POST_SPAN = 14.0        # confirmed change: days at/after onset
RULE_C_MAX_TAIL = 5         # rule C: 2..5 elevated tail readings
RULE_C_MAX_DAYS = 7.0       # rule C: tail younger than this (days)
STEP_MIN_DEX = 0.05         # smallest jump that counts as a step
RISE_MIN_DEX = 0.12         # smallest end-to-end rise that counts
SPIKE_MIN_DEX = 0.10        # smallest peak that counts as a spike
HALF_MIN_DEX = 0.12         # onset crossing sits at least this far above base


def _is_finite_number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) \
        and math.isfinite(x)


def _log10(v):
    return math.log10(v) if v > 0 else -12.0


def _median_or(values, default=0.0):
    return median(values) if values else default


def detect_floor(times, active_y, values):
    """Return a boolean mask (True = floor reading) over the series.

    Two passes: (a) the largest gap in the sorted log-values splits a low
    cluster off, but only when that cluster is tiny in absolute terms
    (a genuine low baseline of a step is not a floor).  A smaller gap
    still splits when the low readings are interleaved with the active
    ones through the whole series (the machine switching off and on),
    which a step baseline -- one early block -- never is.  (b) any
    reading below 5% of the active median is an isolated deep dip.
    """
    n = len(active_y)
    floor = [False] * n
    if n == 0:
        return floor
    order = sorted(range(n), key=lambda i: active_y[i])
    ys = [active_y[i] for i in order]
    # gaps in the sorted log-values, largest first.  The split is searched
    # over ALL gaps, not only those below the median: when the machine is
    # mostly inactive the floor readings are the majority, the median sits
    # inside the floor cluster, and a median-restricted search never finds
    # the floor/active split at all (rule A/B cases then read as a change).
    # The absolute-size guard (low cluster tiny) is what keeps a genuine
    # low baseline of a step from being split off as floor.
    gaps = []
    for k in range(n - 1):
        gaps.append((ys[k + 1] - ys[k], k))
    gaps.sort(reverse=True)
    for gap, k in gaps:
        if gap < FLOOR_GAP_SMALL:
            break
        low_max = max(values[order[j]] for j in range(k + 1))
        if low_max > FLOOR_MAX_ABS:
            continue
        if gap >= FLOOR_GAP_DEX:
            for j in range(k + 1):
                floor[order[j]] = True
            break
        # small gap: accept only when the low readings are interleaved
        # with the active ones in time
        low_set = set(order[:k + 1])
        low_times = [times[i] for i in range(n) if i in low_set]
        up_times = [times[i] for i in range(n) if i not in low_set]
        if not low_times or not up_times:
            continue
        low_after_up = sum(1 for tt in low_times if tt > up_times[0])
        up_before_low = sum(1 for tt in up_times if tt < low_times[-1])
        if low_after_up >= 3 and up_before_low >= 3:
            for j in range(k + 1):
                floor[order[j]] = True
            break
    # isolated deep dips relative to the surviving active median
    kept = [values[i] for i in range(n) if not floor[i]]
    if kept:
        med_v = median(kept)
        if med_v > 0:
            cut = FLOOR_RATIO * med_v
            for i in range(n):
                if not floor[i] and values[i] < cut:
                    floor[i] = True
    return floor


def detect_glitches(t, y):
    """Return a boolean mask (True = glitch) over the active series.

    A glitch disagrees with the median of its 3 predecessors AND the
    median of its 3 successors by more than GLITCH_DEX, while the two
    sides agree with each other.  A real step/spike edge agrees with one
    side, so it survives; a 3+ reading excursion agrees with its own
    side, so it survives too.
    """
    n = len(y)
    glitch = [False] * n
    for i in range(n):
        pre = y[max(0, i - GLITCH_WINDOW):i]
        post = y[i + 1:i + 1 + GLITCH_WINDOW]
        if len(pre) < 2 or len(post) < 2:
            continue
        pre_m = median(pre)
        post_m = median(post)
        if abs(pre_m - post_m) > GLITCH_DEX:
            continue
        if abs(y[i] - pre_m) > GLITCH_DEX and abs(y[i] - post_m) > GLITCH_DEX:
            glitch[i] = True
    return glitch


def _bins(t, y, nbins):
    """Equal-count bins, split wherever a >7 day gap falls inside a bin.

    The bin edges are the plain equal-count ones (so a series without big
    gaps bins exactly as before); a bin mixing the readings before and
    after a long inactive gap would blend two regimes (e.g. a restart
    transient with the pre-gap level), so such a bin is split at the gap.
    Returns (centers, medians, counts, edges) with edges the [lo, hi)
    index ranges of the bins.
    """
    n = len(t)
    if n == 0 or nbins <= 0:
        return [], [], [], []
    nbins = min(nbins, max(1, n // 4))
    edges = []
    for b in range(nbins):
        lo = (b * n) // nbins
        hi = ((b + 1) * n) // nbins
        if hi <= lo:
            continue
        start = lo
        for i in range(lo + 1, hi):
            if t[i] - t[i - 1] > 7.0:
                edges.append((start, i))
                start = i
        edges.append((start, hi))
    centers = [0.5 * (t[lo] + t[hi - 1]) for lo, hi in edges]
    meds = [median(y[lo:hi]) for lo, hi in edges]
    counts = [hi - lo for lo, hi in edges]
    return centers, meds, counts, edges


def _sustained_after(t, y, i, half, t0, allow_gap=7.0):
    """Does the elevation persist after reading i?

    All three must hold: the next reading is within allow_gap days (a
    candidate just before a long inactive gap cannot be confirmed
    across it); the median of the next <=3 readings is still >= half
    (kills lone glitches); and some reading >= half exists at least 2
    days after t0 (kills restart transients, which decay within a
    couple of days, while a short spike still passes because its own
    readings last multi-day).
    """
    if i + 1 >= len(t) or t[i + 1] - t0 > allow_gap:
        return False
    nxt = y[i + 1:i + 4]
    if len(nxt) < 2 or median(nxt) < half:
        return False
    k = bisect.bisect_left(t, t0 + 2.0, i + 1)
    while k < len(t) and t[k] <= t0 + 14.0:
        if y[k] >= half:
            return True
        k += 1
    return False


def _elevated_runs(t, y, level, min_n=3, min_span=2.0):
    """All contiguous runs of >=min_n readings >= level spanning
    >=min_span days.  Returns a list of (t_start, t_end, n)."""
    runs = []
    run_n = 0
    run_t0 = 0.0
    for i in range(len(t)):
        if y[i] >= level:
            if run_n == 0:
                run_t0 = t[i]
            run_n += 1
        else:
            if run_n >= min_n and t[i - 1] - run_t0 >= min_span:
                runs.append((run_t0, t[i - 1], run_n))
            run_n = 0
    if run_n >= min_n and t[-1] - run_t0 >= min_span:
        runs.append((run_t0, t[-1], run_n))
    return runs


def _has_elevated_run(t, y, half, min_n=3, min_span=2.0):
    """Is there one contiguous run of >=min_n readings >= half spanning
    >=min_span days?  Scattered high readings anywhere in the series do
    not count (they are noise, not a spike)."""
    run_n = 0
    run_t0 = 0.0
    for i in range(len(t)):
        if y[i] >= half:
            if run_n == 0:
                run_t0 = t[i]
            run_n += 1
            if run_n >= min_n and t[i] - run_t0 >= min_span:
                return True
        else:
            run_n = 0
    return False


def _find_crossing(t, y, sm, half, allow_gap=7.0):
    """First sustained half-height crossing of the smoothed series.

    Returns (onset, first_elev): onset is the midpoint between the last
    sub-half reading and the first at/above-half reading, first_elev its
    index.  A crossing only counts with >=6 readings spanning >=10 days
    before it and a level that stays up afterwards (kills restart
    transients and lone cycle highs).  Returns (None, None) when nothing
    qualifies.
    """
    for i in range(len(t)):
        if sm[i] < half:
            continue
        if i < MIN_PRE_COUNT:
            continue
        if t[i - 1] - t[0] < MIN_PRE_SPAN:
            continue
        if not _sustained_after(t, y, i, half, t[i], allow_gap):
            continue
        j = i
        while j > 0 and sm[j - 1] >= half:
            j -= 1
        onset = 0.5 * (t[j - 1] + t[j]) if j > 0 else t[j]
        return onset, j
    return None, None


def _fit_rise_onset(t, y, se=0.0):
    """Onset of a gradual rise by a segmented fit (constant, then linear
    in log space, continuous at the break), by least squares over every
    admissible break via prefix sums (O(n)).

    A level crossing fires late on a slow rise and at the second stage
    of a two-stage rise; the fitted break extrapolates the rising line
    back to the baseline.  Returns (break time, slope, constant level),
    or None when no break with a real fitted rise qualifies.

    Convex second model: for an accelerating rise (f=u^2) the linear
    break sits late (the SSE-optimal flat-then-linear break lands at
    u~0.3-0.5 of the post-onset span). A flat-then-quadratic model
    y = c + a*(u-k)^2 matches that truth, so its kink lands near the
    true onset. It is chosen only when it beats the linear fit clearly
    (SSE < 0.85x) AND its kink passes _kink_rises: for linear/slowing
    rises the SSE gate keeps the linear fit, and for steps neither
    model fits a jump, so the kink stays at the jump either way.
    Both models have two free parameters, so the 0.85 bar is a real
    fit advantage, not an overfitting artifact.
    """
    n = len(t)
    if n < MIN_PRE_COUNT + MIN_POST_COUNT:
        return None
    u = [tt - t[0] for tt in t]
    pt = [0.0] * (n + 1)
    py = [0.0] * (n + 1)
    ptt = [0.0] * (n + 1)
    pty = [0.0] * (n + 1)
    pyy = [0.0] * (n + 1)
    pu3 = [0.0] * (n + 1)
    pu4 = [0.0] * (n + 1)
    pu2y = [0.0] * (n + 1)
    for i in range(n):
        ui = u[i]
        u2 = ui * ui
        pt[i + 1] = pt[i] + ui
        py[i + 1] = py[i] + y[i]
        ptt[i + 1] = ptt[i] + u2
        pty[i + 1] = pty[i] + ui * y[i]
        pyy[i + 1] = pyy[i] + y[i] * y[i]
        pu3[i + 1] = pu3[i] + u2 * ui
        pu4[i + 1] = pu4[i] + u2 * u2
        pu2y[i + 1] = pu2y[i] + u2 * y[i]
    total_y = py[n]
    total_yy = pyy[n]
    flat_sse = total_yy - total_y * total_y / n
    best_i = None
    best_sse = None
    best_slope = 0.0
    best_c = 0.0
    best_i_q = None
    best_sse_q = None
    best_a_q = 0.0
    best_c_q = 0.0
    for i in range(MIN_PRE_COUNT, n - MIN_POST_COUNT + 1):
        if t[i - 1] - t[0] < MIN_PRE_SPAN:
            continue
        if t[-1] - t[i] < MIN_POST_SPAN:
            continue
        n2 = n - i
        sy2 = total_y - py[i]
        su2 = pt[n] - pt[i]
        suu2 = ptt[n] - ptt[i]
        suy2 = pty[n] - pty[i]
        ui = u[i]
        sw = su2 - n2 * ui
        sww = suu2 - 2.0 * ui * su2 + n2 * ui * ui
        swy = suy2 - ui * sy2
        det = n * sww - sw * sw
        if det <= 1e-12:
            continue
        c = (total_y * sww - sw * swy) / det
        s = (n * swy - sw * total_y) / det
        if s < 0.0:
            sse = flat_sse
            s = 0.0
            c = total_y / n
        else:
            sse = total_yy - c * total_y - s * swy
        if sse < 0.0:
            sse = 0.0
        if best_sse is None or sse < best_sse:
            best_sse = sse
            best_i = i
            best_slope = s
            best_c = c
        # --- convex (quadratic) second model: y = c + a*(u-ui)^2, u >= ui
        # w = max(0, u-ui); the regression is linear in [1, w^2], so its
        # normal-equation sums come from the same prefix sums (plus u^3,
        # u^4, u^2*y): Sw2, Sw4, Sw2y are the post-break sums of w^2,
        # w^4, w^2*y, expanded in ui.
        su3 = pu3[n] - pu3[i]
        su4 = pu4[n] - pu4[i]
        su2y = pu2y[n] - pu2y[i]
        ui2 = ui * ui
        sw2 = suu2 - 2.0 * ui * su2 + n2 * ui2
        sw4 = su4 - 4.0 * ui * su3 + 6.0 * ui2 * suu2 \
            - 4.0 * ui2 * ui * su2 + n2 * ui2 * ui2
        sw2y = su2y - 2.0 * ui * suy2 + ui2 * sy2
        det_q = n * sw4 - sw2 * sw2
        if det_q <= 1e-12:
            continue
        a_q = (n * sw2y - sw2 * total_y) / det_q
        c_q = (total_y * sw4 - sw2 * sw2y) / det_q
        if a_q < 0.0:
            sse_q = flat_sse
            a_q = 0.0
            c_q = total_y / n
        else:
            sse_q = total_yy - c_q * total_y - a_q * sw2y
        if sse_q < 0.0:
            sse_q = 0.0
        if best_sse_q is None or sse_q < best_sse_q:
            best_sse_q = sse_q
            best_i_q = i
            best_a_q = a_q
            best_c_q = c_q
    if best_i is None:
        return None
    if best_slope * (t[-1] - t[best_i]) < 0.08:
        return None
    # The convex model wins only on a clear SSE advantage with a kink
    # that genuinely rises (the same _kink_rises guard the linear kink
    # faces downstream, applied here so a noise-driven early quad kink
    # cannot smuggle itself in as the fit). The returned slope is the
    # quad's mean slope over the post-kink span (only fit_res[0], the
    # break time, is used downstream).
    if best_i_q is not None and best_a_q > 0.0 \
            and best_a_q * (t[-1] - t[best_i_q]) ** 2 >= 0.08 \
            and best_sse_q < 0.85 * best_sse \
            and _kink_rises(t, y, t[best_i_q], se):
        return t[best_i_q], best_a_q * (t[-1] - t[best_i_q]), best_c_q
    return t[best_i], best_slope, best_c


def _kink_rises(t, y, kink, se):
    """Does the level genuinely rise across a fitted kink?

    The segmented fit's kink is ill-determined for a slow rise (its SSE
    landscape is nearly flat in the break position), so a noise-driven
    kink far before the true onset must be rejected: the median level in
    the 14 days after the kink has to exceed the 14 days before it by a
    clear margin.  A true kink of a slow rise still passes, because the
    post-kink window already climbs.
    """
    pre = [y[i] for i in range(len(t)) if kink - 14.0 <= t[i] < kink]
    post = [y[i] for i in range(len(t)) if kink <= t[i] <= kink + 14.0]
    if len(pre) < 3 or len(post) < 3:
        return False
    return median(post) - median(pre) >= max(0.03, 2.0 * se)


def _local_rise(t, y, t0, t1):
    """How much the level actually rose between t0 and t1: the
    least-squares slope of the readings in [t0, t1) times the interval
    length.  The interval is half-open on purpose: when t1 is a level
    crossing, the reading that first reaches the level is excluded,
    so an abrupt step (flat, then a jump AT the crossing) does not
    inflate the slope — its window is all flat, and the local rise
    is ~0.  Unlike the segmented fit's global slope, this is the
    local climb, so it stays right for a two-stage rise (whose global
    fit slope is diluted by the plateau) and stays ~0 when the
    interval is flat (a steep rise whose fitted kink sits early, in
    still-flat readings)."""
    xs = [t[i] for i in range(len(t)) if t0 <= t[i] < t1]
    ys = [y[i] for i in range(len(t)) if t0 <= t[i] < t1]
    if len(xs) < 4 or xs[-1] - xs[0] < 3.0:
        return 0.0
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0:
        return 0.0
    slope = sum((x - mx) * (yy - my) for x, yy in zip(xs, ys)) / sxx
    return slope * (t1 - t0)


def _low_onset_valid(t, y, low_onset, cross_onset, low, half):
    """Is a low-threshold crossing a genuine departure, not a noise
    bump or a cycle peak before the real change?

    A ramp (or a slow rise) climbs steadily between the low crossing
    and the half-height crossing, so the local rise across that
    stretch covers at least half the low-to-half distance.  A cycle
    peak or noise bump does the opposite: it is high first, then
    dips, and the real rise only starts near the end of the stretch,
    so the local rise across the whole stretch is small.
    """
    return _local_rise(t, y, low_onset, cross_onset) >= 0.5 * (half - low)


def _rule_c_tail(tc, yc, ta, t_last_act, base, sigma):
    """Does rule C fire: a clear upward departure only at the very end,
    2..5 elevated active readings, less than 7 days from the departure
    midpoint to the last active reading?  Binned medians dilute such a
    tail, so this looks at the trailing readings directly."""
    eth = base + max(0.15, 4.0 * sigma)
    run = 0
    for i in range(len(tc) - 1, -1, -1):
        if yc[i] >= eth:
            run += 1
        else:
            break
    if run < 2 or run > RULE_C_MAX_TAIL:
        return False
    first_elev = len(tc) - run
    k = bisect.bisect_left(ta, tc[first_elev]) - 1
    t_last_pre = ta[k] if k >= 0 else tc[first_elev]
    time_c = t_last_act - 0.5 * (t_last_pre + tc[first_elev])
    return time_c < RULE_C_MAX_DAYS


def classify(t_all, v_all):
    """Classify one series. t_all/v_all are parallel lists."""
    n = len(t_all)
    if n < 4:
        return "insufficient_data", None
    pairs = sorted(
        (float(t), float(v)) for t, v in zip(t_all, v_all)
        if _is_finite_number(t) and _is_finite_number(v) and v > 0
    )
    if len(pairs) < 4:
        return "insufficient_data", None
    t_all = [p[0] for p in pairs]
    v_all = [p[1] for p in pairs]
    n = len(pairs)
    y = [_log10(v) for v in v_all]

    # --- floor / active ------------------------------------------------------
    floor = detect_floor(t_all, y, v_all)
    act_idx = [i for i in range(n) if not floor[i]]
    # rule A / rule B on active readings (glitches still counted)
    if len(act_idx) < MIN_ACTIVE:
        return "insufficient_data", None
    t_first_act = t_all[act_idx[0]]
    t_last_act = t_all[act_idx[-1]]
    if t_last_act - t_first_act < MIN_ACTIVE_SPAN:
        return "insufficient_data", None

    # --- glitches (analysis only from here on) ------------------------------
    ta = [t_all[i] for i in act_idx]
    ya = [y[i] for i in act_idx]
    glitch = detect_glitches(ta, ya)
    tc = [ta[i] for i in range(len(ta)) if not glitch[i]]
    yc = [ya[i] for i in range(len(ta)) if not glitch[i]]
    if len(tc) < MIN_ACTIVE:
        return "insufficient_data", None

    # --- binned shape --------------------------------------------------------
    nbins = 10 if len(tc) >= 40 else (6 if len(tc) >= 24 else 4)
    _, meds, counts, edges = _bins(tc, yc, nbins)
    if len(meds) < 3:
        return "no_change", None
    base = median(meds[:3])
    # robust noise scale: within-bin MAD of log-values
    resid = []
    for (lo, hi), m in zip(edges, meds):
        for k in range(lo, hi):
            resid.append(abs(yc[k] - m))
    sigma = 1.4826 * _median_or(resid, 0.0)
    bin_n = _median_or(counts, 1)
    se_bin = sigma / math.sqrt(bin_n) if bin_n > 0 else sigma
    # typical sampling gap: a crossing may only be confirmed across a
    # gap the series itself uses (sparse series have wide gaps)
    diffs = sorted(tc[i + 1] - tc[i] for i in range(len(tc) - 1))
    med_gap = diffs[len(diffs) // 2] if diffs else 1.0
    allow_gap = max(7.0, 2.0 * med_gap)

    peak = max(meds)
    peak_j = meds.index(peak)
    peak_elev = peak - base
    endm = median(meds[-2:])
    total = endm - base
    maxjump = 0.0
    for j in range(len(meds) - 1):
        maxjump = max(maxjump, meds[j + 1] - meds[j])
    jump_sig = max(STEP_MIN_DEX, 4.0 * se_bin)
    spike_sig = max(SPIKE_MIN_DEX, 4.0 * se_bin)

    # 3-point median smoothed series.  A short spike barely moves a bin
    # median, so the binned peak misses it; the smoothed series shows
    # it clearly, and it is also what the onset crossing reads.
    sm = []
    for i in range(len(tc)):
        lo = max(0, i - 1)
        hi = min(len(tc), i + 2)
        sm.append(median(yc[lo:hi]))
    peak_sm = max(sm)
    # end level from the last readings (not the binned endm, which a
    # late spike itself can inflate)
    end_level = _median_or(yc[-5:], endm)

    # --- first departure (bin level) -----------------------------------------
    depart = max(STEP_MIN_DEX, 3.0 * se_bin)
    tau_bin = None
    for j in range(1, len(meds)):
        if meds[j] - base >= depart:
            tau_bin = j
            break
    if tau_bin is None and peak_elev < spike_sig and total < RISE_MIN_DEX \
            and maxjump < jump_sig and (peak_sm - base) < spike_sig:
        if _rule_c_tail(tc, yc, ta, t_last_act, base, sigma):
            return "insufficient_data", None
        return "no_change", None

    # --- spike? ---------------------------------------------------------------
    is_spike = False
    if peak_elev >= spike_sig and (endm - base) <= 0.5 * peak_elev \
            and peak_j >= 1:
        # sustained: one contiguous run of >=3 readings at >= half
        # height spanning >=2 days (scattered highs do not count)
        half_peak = base + 0.5 * peak_elev
        # A recurring operating level is not a spike: if two
        # non-adjacent bins both reach half the peak height, the high
        # level comes back later in the series.  A true spike's high
        # bins are one contiguous block, so this only blocks levels
        # that recur after dipping back down.
        half_bin = base + 0.5 * peak_elev
        high_bins = [j for j, m in enumerate(meds) if m >= half_bin]
        recurring = any(b - a >= 2 for a, b in zip(high_bins, high_bins[1:]))
        if _has_elevated_run(tc, yc, half_peak) and not recurring:
            is_spike = True
    if not is_spike and (peak_sm - base) >= spike_sig:
        # a spike the bins diluted: the smoothed peak is clear, the end
        # level is back near the baseline, and the elevation is one
        # contiguous run (not scattered highs).  The residual bar is
        # tighter than the binned one (0.35 of the peak): a step whose
        # plateau sits well above the baseline is not a spike even if
        # it overshot on the way up.  And the elevation must be a
        # one-off: a weekly cycle or a recurring operating level peaks
        # again elsewhere at a comparable height, and that is not a
        # spike (the bins average cycles out, the smoothed series does
        # not, so this guard is what keeps the smoothed peak honest).
        half_sm = base + 0.5 * (peak_sm - base)
        runs = _elevated_runs(tc, sm, half_sm)
        peak_i = sm.index(peak_sm)
        peak_run = None
        for (a, b, nn) in runs:
            if a <= tc[peak_i] <= b:
                peak_run = (a, b)
                break
        other = False
        if peak_run is not None:
            hi70 = base + 0.7 * (peak_sm - base)
            for (a, b, nn) in _elevated_runs(tc, sm, hi70):
                if b < peak_run[0] - 7.0 or a > peak_run[1] + 7.0:
                    other = True
                    break
        if peak_run is not None and not other \
                and (end_level - base) <= max(0.05, 0.35 * (peak_sm - base)):
            is_spike = True

    # --- onset refinement (half-height crossing) ------------------------------
    # early-post level from the readings around the first departing bin
    tau_approx = tc[(tau_bin * len(tc)) // len(meds)] if tau_bin is not None \
        else tc[peak_j * len(tc) // len(meds)]
    post_window = [yc[i] for i in range(len(tc))
                   if tau_approx <= tc[i] <= tau_approx + 14.0]
    if len(post_window) < 4:
        k = bisect.bisect_left(tc, tau_approx)
        post_window = yc[k:k + 7]
    post_level = _median_or(post_window, peak)
    if is_spike:
        post_level = max(peak, peak_sm)
    if post_level - base < 0.02 \
            and endm - base < max(STEP_MIN_DEX, 3.0 * se_bin):
        # both the early-post level and the end level are at the
        # baseline: no departure at all.  The end-level condition
        # matters across a long gap: the early-post window can sit
        # entirely before the gap (flat), while the rise shows after
        # it; a large end level means the departure is real.
        if _rule_c_tail(tc, yc, ta, t_last_act, base, sigma):
            return "insufficient_data", None
        return "no_change", None


    # The crossing threshold sits at least HALF_MIN_DEX above the base:
    # a recurring high operating level (a fraction of a dex above the
    # median) must not trip the crossing for a slow rise.  If the floored
    # threshold finds no crossing at all (a genuinely small change), fall
    # back to the plain half height.
    #
    # A gradual end-to-end rise is located better by the segmented fit
    # than by a level crossing, which fires late on a slow rise and at
    # the second stage of a two-stage rise.  But the fit kink can sit
    # early on an accelerating rise, where the crossing is exact: pick
    # the fit only when the level rose substantially between the kink
    # and the crossing (the rise really began at the kink).
    sharp = maxjump >= 0.5 * total
    # The segmented fit is computed whenever the total departure is
    # rise-sized, even when the case looks sharp: an accelerating rise
    # concentrates its departure in the last bins and looks like a
    # jump, but its fit kink (+6 days) is far closer to the true onset
    # than the half-height crossing (+22).  The fit is only USED if it
    # passes the fit-line test, the kink-rises test and the
    # beats-baseline test, so an abrupt step (kink ~= crossing, fit
    # rise ~= 0) is unaffected.
    rise_like = (not is_spike and total >= RISE_MIN_DEX)
    fit_res = _fit_rise_onset(tc, yc, se_bin) if rise_like else None
    fit_onset = fit_res[0] if fit_res is not None else None
    half = base + max(0.5 * (post_level - base), HALF_MIN_DEX)
    cross_onset, cross_first = _find_crossing(tc, yc, sm, half, allow_gap)
    if cross_onset is None:
        half = base + 0.5 * (post_level - base)
        cross_onset, cross_first = _find_crossing(tc, yc, sm, half, allow_gap)
    # A low-threshold crossing as well: a finite ramp (or a slow rise)
    # reaches a quarter of its height well before the half-height point,
    # so the half crossing fires mid-ramp, days after the transition
    # began.  The low crossing is only used to refine an already
    # confirmed onset (never to find one), and only when the stretch
    # between the two crossings climbs steadily.
    low = base + max(0.04, 2.5 * se_bin, 0.25 * (post_level - base))
    low_onset, low_first = _find_crossing(tc, yc, sm, low, allow_gap)
    fit_chosen = False
    if fit_res is not None and cross_onset is not None:
        # The kink and the crossing disagree about when the rise began.
        # The readings in between decide, by their own local climb:
        # for a slow linear rise they rise steadily from the kink, for
        # a two-stage rise they rise in stage 1 even though the fit's
        # global slope is diluted by the plateau, and for a steep rise
        # whose kink wandered early they sit flat at the baseline (the
        # rise only began at the crossing, whose onset is already
        # exact).  The window ends at the crossing reading (excluded):
        # an abrupt step's jump sits AT the crossing, and including it
        # would inflate the slope of an otherwise flat window.
        rise_scale = max(total, peak_elev)
        t1 = tc[cross_first] if cross_first is not None \
            and 0 < cross_first < len(tc) else cross_onset
        # The bar is 0.15 of the departure scale: a two-stage rise
        # climbs only ~0.2 of its total between the kink (stage 1)
        # and the half-height crossing (stage 2), and an accelerating
        # rise climbs slowly at first, so a 0.30 bar rejects kinks
        # that sit right on the true onset.  The _kink_rises test
        # below is the guard that keeps a noise uptrend in an
        # otherwise flat pre-step window from passing: its post-kink
        # fortnight barely rises, while a genuine rise already
        # climbs there (a step's jump sits at the crossing and is
        # excluded from the window).
        if _local_rise(tc, yc, fit_onset, t1) \
                >= max(0.04, 0.15 * rise_scale) \
                and _kink_rises(tc, yc, fit_onset, se_bin):
            fit_chosen = True
    if fit_chosen:
        onset = fit_onset
        first_elev = bisect.bisect_left(tc, onset)
        if first_elev >= len(tc):
            first_elev = len(tc) - 1
            onset = tc[first_elev]
    elif cross_onset is not None:
        onset, first_elev = cross_onset, cross_first
    elif fit_onset is not None and _kink_rises(tc, yc, fit_onset, se_bin):
        onset = fit_onset
        first_elev = bisect.bisect_left(tc, onset)
        if first_elev >= len(tc):
            first_elev = len(tc) - 1
            onset = tc[first_elev]
    else:
        onset, first_elev = None, None
    if first_elev is None:
        if _rule_c_tail(tc, yc, ta, t_last_act, base, sigma):
            return "insufficient_data", None
        return "no_change", None

    # recompute the baseline from the readings strictly before the onset
    # (the binned baseline can be inflated by an early restart transient)
    pre_y = [yc[i] for i in range(len(tc)) if tc[i] < onset]
    if len(pre_y) >= MIN_PRE_COUNT:
        base_pre = median(pre_y)
        # measure the post-onset level from the fortnight after the
        # onset itself: the tau_approx window sits before a slow rise
        # and would understate the departure.  If the fortnight is
        # cut short by a long gap (its readings span < 7 days), the
        # level it measures is the tiny pre-gap rise, not the
        # departure: fall back to the next 7 readings after the onset,
        # which reach past the gap.
        post2_idx = [i for i in range(len(tc))
                     if onset <= tc[i] <= onset + 14.0]
        if len(post2_idx) >= 4 \
                and tc[post2_idx[-1]] - onset >= 7.0:
            post_level2 = median([yc[i] for i in post2_idx])
        else:
            k = bisect.bisect_left(tc, onset)
            post_level2 = _median_or(yc[k:k + 7], post_level)
        # a fit-located slow rise is only slightly above its baseline
        # in the first fortnight, so the level check below (tuned for
        # steps) must not reject it: the fit itself validated the rise
        if not fit_chosen and post_level2 - base_pre < max(STEP_MIN_DEX, 3.0 * se_bin) \
                and not is_spike:
            return "no_change", None
        base = base_pre
        half = base + 0.5 * (post_level - base)

    # --- confirmation / rule C ------------------------------------------------
    post_idx = [i for i in range(len(tc)) if tc[i] >= onset]
    post_span = (tc[-1] - onset) if post_idx else 0.0
    # rule C: tail-only departure, 2..5 elevated readings, < 7 days to go
    elev = [i for i in range(len(tc))
            if tc[i] >= tc[first_elev] and yc[i] >= half]
    n_tail = len(elev)
    # last pre-departure ACTIVE timestamp (floor-excluded, glitches kept)
    k = bisect.bisect_left(ta, tc[first_elev]) - 1
    t_last_pre = ta[k] if k >= 0 else tc[first_elev]
    time_c = t_last_act - 0.5 * (t_last_pre + tc[first_elev])
    if 2 <= n_tail <= RULE_C_MAX_TAIL and time_c < RULE_C_MAX_DAYS:
        return "insufficient_data", None
    if len(post_idx) < MIN_POST_COUNT or post_span < MIN_POST_SPAN:
        # too little post-onset evidence to confirm a change; a tail-only
        # departure is insufficient data, an early transient is no change
        if n_tail <= RULE_C_MAX_TAIL and tc[-1] - tc[first_elev] < 14.0:
            return "insufficient_data", None
        return "no_change", None

    # --- recurring-level guard ------------------------------------------------
    # A level that was already reached before the onset is a recurring
    # operating level (or a cycle peak), not a new change: if a
    # substantial share of the readings in the second half of the
    # pre-onset period already sat at/above the half-height of the
    # departure, the "change" is not new.  Only the recent half counts:
    # an early high regime that ended long before the onset (a return
    # to an earlier high regime after a confirmed step) does not block
    # the step.  A single short run (a restart transient) does not
    # block either: the highs must be spread over at least two
    # separate runs, or cover nearly half the recent pre-onset period.
    if onset is not None and first_elev is not None:
        # The departure's settled level, not the early-post level: the
        # early-post window sits before a slow rise and would put the
        # half-height inside the baseline noise (dev-1's post level is
        # 0.09 dex above a base it underestimates, so half its pre-onset
        # readings clear it).  The end level (plateau for a step, end
        # of the rise, peak for a spike) is the level the change
        # actually reaches.
        ref_level = max(peak, peak_sm) if is_spike else endm
        half_pre = base + 0.5 * (ref_level - base)
        pre_idx = [i for i in range(len(tc)) if tc[i] < onset]
        if len(pre_idx) >= 8:
            recent = pre_idx[len(pre_idx) // 2:]
            highs = [i for i in recent if yc[i] >= half_pre]
            frac_high = len(highs) / len(recent)
            runs_high = 0
            prev = None
            for i in highs:
                if prev is None or tc[i] - tc[prev] > 3.0:
                    runs_high += 1
                prev = i
            if frac_high >= 0.30 and (runs_high >= 2 or frac_high >= 0.45):
                return "no_change", None

    # --- label ----------------------------------------------------------------
    if is_spike:
        label = "spike_recovery"
    else:
        # Tail rise: does the level keep rising through the end, or has
        # it settled on a plateau?  The old first-vs-last-quarter test
        # counted the transition itself as a rise, so a finite ramp
        # (rising, then flat) read as a sustained rise.  Fit a line to
        # the readings in the last HALF of the post-onset TIME span
        # instead -- both past any finite ramp, so a ramp-step reads
        # flat there while a rise (even a slowing one) still climbs.
        # The half-span window also averages a weekly cycle out far
        # better than a quarter-span one, so a step's plateau no
        # longer shows a spurious tail slope from one cycle crest.
        # Count-based windows misalign when sampling is uneven or floor
        # readings thin the series, and three bin medians a side are
        # too noisy (they wandered by 0.06 dex on a flat plateau).
        post_t = [tc[i] for i in post_idx]
        post_y = [yc[i] for i in post_idx]
        t_lo = onset + 0.50 * (tc[-1] - onset)
        tail = [(tt, yy) for tt, yy in zip(post_t, post_y) if tt >= t_lo]
        tail_rise = 0.0
        if len(tail) >= 4 and tail[-1][0] - tail[0][0] >= 5.0:
            n_t = len(tail)
            mt = sum(tt for tt, _ in tail) / n_t
            my = sum(yy for _, yy in tail) / n_t
            sxx = sum((tt - mt) ** 2 for tt, _ in tail)
            sxy = sum((tt - mt) * (yy - my) for tt, yy in tail)
            if sxx > 0:
                tail_rise = (sxy / sxx) * (tail[-1][0] - tail[0][0])
        tail_sig = max(0.05, 3.0 * se_bin)
        # Early climb: how much of the departure is already there a
        # fortnight after the onset?  A step (abrupt, or a ramp of at
        # most ~15 days) has essentially reached its plateau by then;
        # a rise is still climbing (a slowing rise is at ~0.6 of its
        # total, a linear one at ~0.4, an accelerating one lower).
        # This is the step-vs-rise test that bin jumps cannot give:
        # a jump split across two bins understates the single-bin
        # maxjump (so the step reads as a rise), while a rise
        # concentrated in few bins overstates it (so the rise reads
        # as a step).  The fortnight window is the same one used for
        # the post-onset level, with the same gap fallback.
        post2 = [yc[i] for i in range(len(tc))
                 if onset <= tc[i] <= onset + 14.0]
        if len(post2) < 4:
            k = bisect.bisect_left(tc, onset)
            post2 = yc[k:k + 7]
        early = _median_or(post2, post_level) - base
        early_frac = early / total if total > 0 else 0.0
        if total >= RISE_MIN_DEX and tail_rise >= tail_sig:
            label = "sustained_rise"
        elif maxjump >= jump_sig and early_frac >= 0.7:
            label = "step_stable"
        elif total >= RISE_MIN_DEX and early_frac < 0.7:
            label = "sustained_rise"
        elif maxjump >= jump_sig:
            label = "step_stable"
        elif total >= RISE_MIN_DEX:
            label = "sustained_rise"
        else:
            label = "step_stable"

    # --- onset refinement for ramps -----------------------------------------
    # When the fit was not chosen, the onset is the half-height crossing,
    # which fires mid-ramp for a finite ramp (and late for a slow rise).
    # Pull it back to the low-threshold crossing when that crossing is
    # close behind the half crossing and the stretch between them climbs
    # steadily (a genuine departure, not a cycle peak or noise bump).
    if not fit_chosen and low_onset is not None and cross_onset is not None \
            and onset is not None and low_onset < onset \
            and onset - low_onset <= 25.0 \
            and _low_onset_valid(tc, yc, low_onset, cross_onset, low, half):
        onset = low_onset

    onset = min(max(onset, t_all[0]), t_all[-1])
    return label, round(float(onset), 4)


def process_file(in_path, out_path):
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        ts = data.get("timestamps", [])
        vs = data.get("values", [])
        if not isinstance(ts, list) or not isinstance(vs, list):
            raise ValueError("bad input shape")
        m = min(len(ts), len(vs))
        label, onset = classify(ts[:m], vs[:m])
    except Exception:
        label, onset = "insufficient_data", None
    out = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(out, separators=(",", ":")) + "\n")


def main(argv=None):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        process_file(os.path.join(in_dir, name),
                     os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
