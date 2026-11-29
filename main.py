#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Entry for the make.fun bounty "Vibration Trend Classification and Onset
Estimation" (program/v1, Python 3.13 standard library only).

Reads one JSON line per case from MAKEFUN_INPUT_DIR (default /input):
{"timestamps": [...elapsed days...], "values": [...amplitudes...]}
and writes one JSON line per case to MAKEFUN_OUTPUT_DIR (default /output)
with the same stem: {"label": <one of five>, "onset_time": <days|null>}.

Method (see the brief's labels and rules A/B/C):
  1. Split off the low "floor" readings logged while the machine is inactive:
     the values form a tight low cluster separated from the operating levels
     by a multiplicative gap; the first such gap (>= 1.4x) in the sorted
     values marks the floor.  No such gap means everything is active.
  2. Rules A (fewer than 15 active readings) and B (active span under 14
     days) give insufficient_data outright.
  3. Drop isolated glitches (a reading far from the medians on both sides)
     for the analysis, but keep them for the rule A/B counts and spans.
  4. Bin the clean active readings in time and take per-bin medians, which
     averages over daily/weekly cycles and recurring operating levels while
     keeping real shifts.
  5. A late baseline clearly above the early one (beyond a 15% margin) is a
     rise or a step; a mid-series excursion that recovers is a spike;
     otherwise, if only the last few readings are elevated, rule C gives
     insufficient_data; otherwise no_change.
  6. Onset: the binned curve's crossing of the midpoint between the early
     and late levels, walked back to the last bin at or below the
     pre-change envelope (90th percentile of the bins sitting near the
     early level).  The walk-back is what separates a real departure from
     a recurring high operating level.
  7. A candidate change must be confirmed (>= 6 readings spanning >= 10
     days strictly before onset, >= 7 at/after onset spanning >= 14 days).
  8. Step vs sustained rise: the transition ends once the series is 60%
     of the way to the late level; if the first third of the
     post-transition bins still sits clearly below the last third (by
     more than 5% of the whole change and twice the post-transition
     spread), it keeps climbing and is a rise, otherwise it has
     plateaued and is a step (abrupt, across a gap, or along a finite
     ramp).

Deterministic: no randomness, no wall-clock use, so two runs on the same
input write identical bytes.
"""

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

# A reading is "active" when it sits above this split of the value range.
FLOOR_GAP = 1.4
# A change must clear the noise envelope by at least this much.
MIN_CHANGE = 0.15
# A spike must peak this far above the early baseline (smoothed).
SPIKE_PEAK = 1.35
SPIKE_EXCURSION = 1.25
# Recovery means back within this factor of the early baseline.
RECOVERY = 1.35


def floor_threshold(ts, vs):
    """Upper edge of the inactive-floor cluster, or None if there is none.

    The floor is the lowest cluster of values; it is separated from the
    operating levels by a multiplicative gap.  Returns the geometric mean
    of the two values bracketing the first gap >= FLOOR_GAP in the sorted
    values, or None when no such gap exists.  But a large step has the
    same signature, so a split is only a floor when the two clusters
    overlap in time: floor readings are scattered through inactive
    periods across the series, while a step's low cluster ends where its
    high cluster begins.
    """
    s = sorted(vs)
    thr = None
    for i in range(len(s) - 1):
        lo, hi = s[i], s[i + 1]
        if lo > 0 and hi / lo >= FLOOR_GAP:
            thr = math.sqrt(lo * hi)
            break
    if thr is None:
        return None
    low_times = [t for t, v in zip(ts, vs) if v < thr]
    high_times = [t for t, v in zip(ts, vs) if v >= thr]
    if not low_times or not high_times:
        return None
    if max(low_times) < min(high_times):
        # Low cluster entirely before the high one: a step, unless the
        # high cluster itself trends strongly upward (then the low
        # cluster is an inactive period before a rising series, not a
        # pre-step level).
        high = sorted((t, v) for t, v in zip(ts, vs) if v >= thr)
        k = max(1, len(high) // 3)
        first_med = median([v for _, v in high[:k]])
        last_med = median([v for _, v in high[-k:]])
        if first_med > 0 and last_med <= 1.5 * first_med:
            return None  # a step: the low level is the pre-step baseline
        return thr
    # Overlapping in time (floor readings scattered through the series),
    # or the high cluster first (sensor went inactive at the end):
    # a genuine floor.
    return thr


def remove_glitches(ts, vs):
    """Drop isolated sensor glitches, keeping sustained structure.

    A reading is a glitch when it lies far (>3x, or <1/3x) from the median
    of its neighbours on BOTH sides (or the one side that exists at an
    edge).  A step's first new-level reading agrees with the side after
    it, and a spike's readings agree with each other, so neither is
    dropped; a lone spike disagrees with both sides and is dropped.
    """
    n = len(vs)
    out_t, out_v = [], []
    for i in range(n):
        left = vs[max(0, i - 3):i]
        right = vs[i + 1:i + 4]
        drop = False
        if left and right:
            ref_lo = min(median(left), median(right))
            ref_hi = max(median(left), median(right))
            if vs[i] > 3.0 * ref_hi or vs[i] < ref_lo / 3.0:
                drop = True
        elif left:
            ref = median(left)
            if vs[i] > 3.0 * ref or vs[i] < ref / 3.0:
                drop = True
        elif right:
            ref = median(right)
            if vs[i] > 3.0 * ref or vs[i] < ref / 3.0:
                drop = True
        if not drop:
            out_t.append(ts[i])
            out_v.append(vs[i])
    return out_t, out_v


def _mad(xs):
    """Median absolute deviation of a non-empty list."""
    m = median(xs)
    return median([abs(x - m) for x in xs])


def _pct(xs, q):
    """q-th percentile (0..1) of a non-empty list, linear interpolation."""
    s = sorted(xs)
    if len(s) == 1:
        return s[0]
    pos = q * (len(s) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (pos - lo)


def bin_series(ts, vs):
    """Time-bin the clean active readings; one median per bin.

    Bin width is span/80 (at least 1 day, at most 10), so the binned series
    has at most ~80 points however dense the sampling is, and each bin's
    median averages over cycles and recurring levels.  Returns a list of
    (centre_time, median_value, reading_count, first_time, last_time).
    """
    span = ts[-1] - ts[0]
    width = min(max(span / 80.0, 1.0), 10.0)
    buckets = {}
    for t, v in zip(ts, vs):
        k = int((t - ts[0]) / width)
        buckets.setdefault(k, []).append((t, v))
    out = []
    for k in sorted(buckets):
        pts = buckets[k]
        vals = [p[1] for p in pts]
        times = [p[0] for p in pts]
        out.append((median(times), median(vals), len(pts), times[0], times[-1]))
    return out


def _pre_envelope(bv, b_early):
    """High edge of the pre-change level: 90th percentile of the bins that
    sit near the early level (within 1.5x of it).  Bins far above it belong
    to the change itself, so they do not inflate the envelope; recurring
    high operating levels within 1.5x do count, which is what keeps a
    level switch from looking like a departure."""
    near = [v for v in bv if v <= 1.5 * b_early]
    if len(near) < 8:
        # Too few pre-crossing bins for a percentile to be meaningful
        # (a brief transient would dominate it): fall back to a
        # conservative envelope just above the early level.
        return 1.15 * b_early
    return _pct(near, 0.9)


def _walk_back_onset(bins, from_idx, envelope):
    """Onset from a crossing: the boundary after the last bin at/below the
    pre-change envelope, walking back from the crossing bin."""
    if from_idx <= 0:
        return bins[0][0]
    j = from_idx - 1
    while j >= 0 and bins[j][1] > envelope:
        j -= 1
    if j < 0:
        return bins[0][0]
    if j + 1 < len(bins):
        return (bins[j][4] + bins[j + 1][3]) / 2.0
    return bins[j][4]


def _tail_run(cv, pre_med):
    """Length of the trailing run of clearly elevated clean readings and
    the index where it starts."""
    k = 0
    for i in range(len(cv) - 1, -1, -1):
        if cv[i] > 1.3 * pre_med:
            k += 1
        else:
            break
    return k, len(cv) - k


def classify(ts, vs):
    """Return (label, onset_time_or_None) for one series."""
    n = len(ts)
    if n < 4:
        return "insufficient_data", None
    # A series that never rises above the floor band was never active.
    if max(vs) < 0.15:
        return "insufficient_data", None

    thr = floor_threshold(ts, vs)
    at = [ts[i] for i in range(n) if thr is None or vs[i] > thr]
    av = [vs[i] for i in range(n) if thr is None or vs[i] > thr]

    # Rule A: fewer than 15 active readings (glitches count).
    if len(at) < 15:
        return "insufficient_data", None
    # Rule B: active span under 14 days (glitches count as timestamps).
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    ct, cv = remove_glitches(at, av)
    if len(ct) < 15:
        return "insufficient_data", None

    bins = bin_series(ct, cv)
    bt = [b[0] for b in bins]
    bv = [b[1] for b in bins]
    nb = len(bins)
    # Early baseline: median of the clean readings in the first 20% of
    # the time span (reading-weighted, so one cycle phase or a brief
    # restart transient cannot move it; narrow enough that an onset as
    # early as day 10 cannot pull it to the new level).  Late baseline:
    # median of the clean readings in the last 15% of the span (narrow,
    # so a step late in the series still reads as its new level).
    t0, t1 = ct[0], ct[-1]
    early_vals = [v for t, v in zip(ct, cv) if t < t0 + 0.2 * (t1 - t0)]
    late_vals = [v for t, v in zip(ct, cv) if t > t0 + 0.85 * (t1 - t0)]
    b_early = median(early_vals) if len(early_vals) >= 3 else \
        median(bv[:max(3, (3 * nb) // 10)])
    b_late = median(late_vals) if len(late_vals) >= 3 else \
        median(bv[-max(3, (15 * nb) // 100):])

    # Noise envelope from the quietest stretch of the binned series.
    noise_rel = 0.0
    if nb >= 8:
        best = None
        for i in range(nb - 7):
            w = bv[i:i + 8]
            m = median(w)
            if m > 0:
                r = _mad(w) / m
                if best is None or r < best:
                    best = r
        noise_rel = best if best is not None else 0.0
    change_factor = 1.0 + max(MIN_CHANGE, 2.5 * noise_rel)

    onset = None
    label = None
    envelope = b_early

    # --- candidate: mid-series excursion that recovers (spike) ----------
    # Checked first: a spike's tail sits above the early baseline ("mostly"
    # recovered), which would otherwise look like a small rise/step.
    sm_max = max(bv)
    if sm_max > SPIKE_PEAK * b_early:
        pk = bv.index(sm_max)
        # An excursion is a contiguous elevation: a gap of >5 days with
        # no readings breaks it (bins are only built where readings
        # exist, so adjacent bin indices can be weeks apart in time).
        lo_i = pk
        while (lo_i > 0 and bv[lo_i - 1] > SPIKE_EXCURSION * b_early
               and bins[lo_i][3] - bins[lo_i - 1][4] <= 5.0):
            lo_i -= 1
        hi_i = pk
        while (hi_i < nb - 1 and bv[hi_i + 1] > SPIKE_EXCURSION * b_early
               and bins[hi_i + 1][3] - bins[hi_i][4] <= 5.0):
            hi_i += 1
        exc_readings = sum(bins[i][2] for i in range(lo_i, hi_i + 1))
        exc_days = bins[hi_i][4] - bins[lo_i][3]
        post = [cv[i] for i, t in enumerate(ct)
                if t > bins[hi_i][4]]
        rec_med = median(post) if len(post) >= 5 else None
        if (exc_readings >= 4 and exc_days >= 2.0
                and b_late <= RECOVERY * b_early
                and rec_med is not None and rec_med <= RECOVERY * b_early):
            envelope = _pre_envelope(bv[:max(0, lo_i - 1)], b_early)
            onset = _walk_back_onset(bins, lo_i, envelope)
            label = "spike_recovery"

    # --- candidate: late baseline clearly above the early one -----------
    if label is None and b_late > change_factor * b_early:
        # Crossing of the midpoint between the early and late levels,
        # sustained: the median of the next 5 bins must also clear it, so
        # a brief restart transient cannot trigger it.  The midpoint is
        # halfway (0.5): the pre-change baseline can drift by ~20%, and a
        # lower crossing is tripped by the drift itself.
        mid = b_early + 0.5 * (b_late - b_early)
        cross_idx = None
        for i in range(nb):
            if bv[i] > mid:
                follow = bv[i:i + 5]
                if len(follow) >= 3 and median(follow) > mid:
                    cross_idx = i
                    break
        if cross_idx is not None:
            envelope = _pre_envelope(bv[:max(0, cross_idx - 1)], b_early)
            onset = _walk_back_onset(bins, cross_idx, envelope)
            label = "rise_or_step"

    # --- no candidate: rule C tail departure, else no change ------------
    if label is None:
        if _rule_c(ct, cv, at, b_early):
            return "insufficient_data", None
        return "no_change", None

    # --- confirmation: enough readings on both sides of onset ----------
    pre = [t for t in ct if t < onset]
    post = [t for t in ct if t >= onset]
    if (len(pre) < 6 or len(post) < 7
            or (len(pre) >= 2 and pre[-1] - pre[0] < 10.0)
            or (len(post) >= 2 and post[-1] - post[0] < 14.0)):
        return "insufficient_data", None

    if label == "spike_recovery":
        return "spike_recovery", round(onset, 4)

    # --- step vs sustained rise -----------------------------------------
    return _step_or_rise(bins, ct, cv, b_early, b_late, onset, envelope)


def _rule_c(ct, cv, at, b_early):
    """Rule C: a clear upward departure only at the very end.

    The last 2-5 elevated clean readings, with the tail shorter than 7
    days measured from the midpoint between the last pre-departure active
    timestamp and the first elevated tail timestamp (full active stamps,
    glitches included).  A return to an earlier high regime does not
    trigger it: if the tail sits near the early baseline, it is a return.
    """
    if len(cv) < 7:
        return False
    pre = cv[:-5] if len(cv) > 5 else []
    if not pre:
        return False
    pre_med = median(pre[-10:])
    k, start = _tail_run(cv, pre_med)
    if k < 2 or k > 7:
        return False
    tail_med = median(cv[start:])
    if tail_med <= 1.3 * pre_med:
        return False
    if tail_med <= RECOVERY * b_early:
        return False  # a return to an earlier high regime, not a departure
    t_last = at[-1]
    t_first = ct[start]
    t_pre = at[0]
    for t in at:
        if t < t_first:
            t_pre = t
        else:
            break
    midpoint = (t_pre + t_first) / 2.0
    if k <= 5:
        return (t_last - midpoint) < 7.0
    # 6-7 elevated tail readings: confirmed only with a >= 14 day span.
    return (t_last - t_first) < 14.0


def _step_or_rise(bins, ct, cv, b_early, b_late, onset, envelope):
    """Decide step_stable vs sustained_rise and return (label, onset)."""
    bt = [b[0] for b in bins]
    bv = [b[1] for b in bins]
    # Last clean reading at the old level before the onset.
    last_old = None
    for i, (t, v) in enumerate(zip(ct, cv)):
        if t < onset and v <= envelope:
            last_old = i
    # First clean reading at (60% of the way to) the late level: the
    # transition is over once the series is most of the way there, so a
    # gradual rise still leaves a post-transition window to judge.
    target = b_early + 0.6 * (b_late - b_early)
    first_new = None
    for i, (t, v) in enumerate(zip(ct, cv)):
        if t >= onset and v >= target:
            first_new = i
            break
    if last_old is not None and first_new is not None:
        # Still climbing at the end?  A step (abrupt or along a finite
        # ramp) reaches its plateau and stays there; a rise keeps
        # climbing.  Compare the first third of the post-transition
        # bins with the last third: the gap must clear both 5% of the
        # whole change and twice the post-transition spread (MAD), so
        # a noisy plateau or a slow post-step drift is not mistaken
        # for a sustained rise.
        post_y = [bv[i] for i in range(len(bins))
                  if bt[i] >= ct[first_new]]
        climbing = False
        if len(post_y) >= 4:
            k = max(1, len(post_y) // 3)
            first_med = median(post_y[:k])
            last_med = median(post_y[-k:])
            noise = _mad(post_y)
            climbing = ((last_med - first_med)
                        > max(0.05 * (b_late - b_early), 2.0 * noise))
        if climbing:
            return "sustained_rise", round(onset, 4)
        return "step_stable", round(onset, 4)
    return "step_stable", round(onset, 4)


def _process(in_path, out_path):
    with open(in_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    ts = [float(x) for x in data["timestamps"]]
    vs = [float(x) for x in data["values"]]
    m = min(len(ts), len(vs))
    ts, vs = ts[:m], vs[:m]
    # Input is promised strictly increasing; sort defensively by time.
    pairs = sorted(zip(ts, vs))
    ts = [p[0] for p in pairs]
    vs = [p[1] for p in pairs]
    label, onset = classify(ts, vs)
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None:
            onset = ts[0]
        onset = min(max(onset, ts[0]), ts[-1])
    else:
        onset = None
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


def main(argv=None):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    for fn in names:
        stem = fn[:-3]
        _process(os.path.join(in_dir, fn),
                 os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
