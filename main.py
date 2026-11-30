"""Vibration trend classification and onset estimation.

Reads .in files (one JSON line: {"timestamps": [...], "values": [...]})
from MAKEFUN_INPUT_DIR (default /input) and writes .out files
({"label": ..., "onset_time": ...}) to MAKEFUN_OUTPUT_DIR (default /output).

Method, in log-amplitude space throughout:
  1. Mark inactive ("floor") readings: a global low cluster far below the
     operating level that is sampled more sparsely than operating readings
     (or sits at the tiny absolute floor level), and isolated low readings
     far below their time neighbours' level (windows run over readings not
     already flagged as floor).  A genuine low plateau before a big step
     is neither.
  2. Rules A/B on the active readings (fewer than 15, or span under 14
     days) give insufficient_data.
  3. Operating levels: the median over a +-1-bin window around each bin
     centre.  A single bin's median flips between two recurring operating
     levels when a sparse bin holds a majority of low readings, while the
     windowed median tracks their geometric mean, which moves only when
     the underlying level moves.  The baseline is the histogram mode of
     the active readings in the first 30% of the span (capped at 60 days):
     a median is dragged between two operating levels or up by a restart
     transient, while the mode picks the dominant level.
  4. Departure scan: the first bin above baseline*1.15 whose elevation is
     sustained (most of the next few active readings above the line, and
     not a brief decaying restart transient) and confirmed (>=6 readings
     before onset spanning >=10 days, >=7 at/after onset spanning >=14
     days) is the change.  A departure that cannot be confirmed is
     insufficient data, as is a clear 2-5 reading elevated tail at the
     very end (rule C).
  5. Shape after onset: a peak that falls back near the baseline is a
     spike; a level that keeps rising through the end is a sustained rise;
     a level that flattens is a step.
  6. Onset: for a step, the first sustained active reading above 25% of
     the log-change from the pre-departure level to the plateau; for a
     spike, halfway to the peak; for a rise, a straight line fitted to the
     post-departure levels extrapolated back to the local pre-departure
     level.
Only the Python standard library is used.
"""
import json
import math
import os
from pathlib import Path

LN35 = math.log(3.5)
LN3 = math.log(3.0)
LN6 = math.log(6.0)
LN2 = math.log(2.0)


def _med(a):
    a = sorted(a)
    n = len(a)
    return a[n // 2] if n % 2 else 0.5 * (a[n // 2 - 1] + a[n // 2])


def _pct(a, q):
    a = sorted(a)
    n = len(a)
    if n == 1:
        return a[0]
    return a[min(n - 1, max(0, int(q * (n - 1))))]


def _linfit(xs, ys):
    """Least-squares line; returns (slope, intercept) or None."""
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return None
    slope = sum((x - mx) * (yy - my) for x, yy in zip(xs, ys)) / den
    return slope, my - slope * mx


def classify(ts, vs):
    n = len(ts)
    if n == 0:
        return "insufficient_data", None
    y = [math.log(v) if v > 0 else -30.0 for v in vs]

    # ---- 1. inactive / floor readings -----------------------------------
    low = [False] * n
    # (a) a global low cluster: values hugging the series minimum.
    ymin = min(y)
    fvals = [v for v in y if v <= ymin + LN2]
    f = _med(fvals)
    cand = [i for i in range(n) if y[i] < f + LN3]
    if cand and len(cand) < 0.6 * n:
        cs = set(cand)
        rest = [y[i] for i in range(n) if i not in cs]
        if rest and _pct(rest, 0.9) - f > LN6:
            nc = [i for i in range(n) if i not in cs]
            dens_c = len(cand) / max(1e-9, ts[cand[-1]] - ts[cand[0]])
            dens_n = len(nc) / max(1e-9, ts[nc[-1]] - ts[nc[0]]) if len(nc) > 1 else 1e9
            # floor stretches are sampled more sparsely than operating
            # readings, or sit at the tiny absolute floor level; a genuine
            # low plateau before a big step is neither.
            if dens_c < 0.7 * dens_n or math.exp(f) < 0.5:
                for i in cand:
                    low[i] = True
    # (b) isolated low readings: far below their time neighbours' level.
    # Windows run over readings not already flagged as floor, so a floor
    # stretch does not drag the neighbourhood level down.  The min of the
    # two sides keeps a genuine pre-step plateau from looking low.
    keep = [i for i in range(n) if not low[i]]
    pos = {v: k for k, v in enumerate(keep)}
    for i in keep:
        k = pos[i]
        lv = []
        p = [y[j] for j in keep[max(0, k - 24):k]]
        q = [y[j] for j in keep[k + 1:k + 25]]
        if p:
            lv.append(_pct(p, 0.8))
        if q:
            lv.append(_pct(q, 0.8))
        if lv and y[i] < min(lv) - LN35:
            low[i] = True
    act = [i for i in range(n) if not low[i]]
    if not act:
        return "insufficient_data", None

    # ---- 2. rules A / B --------------------------------------------------
    na = len(act)
    t_first, t_last = ts[act[0]], ts[act[-1]]
    span = t_last - t_first
    if na < 15:
        return "insufficient_data", None
    if span < 14.0:
        return "insufficient_data", None
    ay = [y[i] for i in act]
    at = [ts[i] for i in act]

    # ---- 3. operating levels: median over a +-1-bin window -------------
    # A lone low operating reading cannot set the level on its own, and a
    # sparse bin cannot flip the level between two operating levels.
    w = max(2.0, span / 30.0)
    bins = {}
    for i in act:
        bins.setdefault(int((ts[i] - t_first) // w), []).append(y[i])
    ks = sorted(bins)
    tb = [t_first + (k + 0.5) * w for k in ks]
    lb = []
    for idx, k in enumerate(ks):
        vals = bins[k]
        if idx > 0:
            vals = vals + bins[ks[idx - 1]]
        if idx + 1 < len(ks):
            vals = vals + bins[ks[idx + 1]]
        lb.append(_med(vals))
    m = len(lb)
    # Baseline: the histogram mode of the active readings in the first
    # 30% of the active span.  A median is dragged between two recurring
    # operating levels (or up by a restart transient); the mode picks the
    # dominant level, which is the one a later departure is measured from.
    early = [y[i] for i in act if ts[i] <= t_first + min(0.3 * span, 60.0)]
    if len(early) < 5:
        early = [y[i] for i in act[:max(5, len(act) // 3)]]
    hist = {}
    for v in early:
        hist.setdefault(round(v / 0.1), []).append(v)
    bk = max(hist, key=lambda k: (len(hist[k]), k))
    base = _med(hist[bk])

    def confirmed(anchor):
        pre = [j for j in range(na) if at[j] < anchor]
        post = [j for j in range(na) if at[j] >= anchor]
        if len(pre) < 6:
            return False, "pre_count"
        if len(post) < 7:
            return False, "post_count"
        if at[pre[-1]] - at[pre[0]] < 10.0:
            return False, "pre_span"
        if at[post[-1]] - at[post[0]] < 14.0:
            return False, "post_span"
        return True, ""

    def sustained_from(t0, thr):
        """First active reading at/after t0 above thr whose following five
        active readings stay above thr/1.03 (a real departure, not a lone
        glitch or a noise reading).  Returns its time or None."""
        for j in range(na):
            if at[j] < t0:
                continue
            if ay[j] > thr:
                nxt = ay[j + 1:j + 6]
                if nxt and _med(nxt) > thr - math.log(1.03):
                    return at[j]
        return None

    def elevated_run(t0):
        """Sustained elevation starting near t0: most of the next few active
        readings above base*1.15, and not a brief decaying restart
        transient (readings falling steeply back toward base within days)."""
        r0 = None
        for j in range(na):
            if at[j] >= t0 - w and ay[j] > base + math.log(1.2):
                r0 = j
                break
        if r0 is None:
            return False, None
        nxt = [ay[j] for j in range(r0, min(na, r0 + 6))]
        need = min(4, len(nxt))
        if len(nxt) < 2 or sum(1 for v in nxt if v > base + math.log(1.15)) < need:
            return False, None
        run = []
        for j in range(r0, na):
            if ay[j] > base + math.log(1.1):
                run.append(j)
            elif run:
                break
        if len(run) >= 3 and at[run[-1]] - at[run[0]] < 4.0:
            fit = _linfit([at[j] for j in run], [ay[j] for j in run])
            if fit is not None and fit[0] * (at[run[-1]] - at[run[0]]) < -math.log(1.25):
                return False, None
        return True, at[r0]

    # ---- 4. departure scan ------------------------------------------------
    tail_unconfirmed = False
    dep = None
    anchor = None
    for j in range(m):
        if lb[j] <= base + math.log(1.15):
            continue
        nxt_ok = (j + 1 < m and tb[j + 1] - tb[j] <= 2.5 * w
                  and lb[j + 1] > base + math.log(1.08))
        if not nxt_ok and lb[j] <= base + math.log(1.25):
            continue
        ok, r0t = elevated_run(tb[j] - w)
        if not ok:
            continue
        ref = base
        if j >= 2:
            ref = _med(lb[j - 2:j])
        pre = sustained_from(tb[j] - 3.0 * w, ref + math.log(1.05))
        anch = pre if pre is not None else tb[j]
        if r0t is not None:
            anch = min(anch, r0t)
        good, why = confirmed(anch)
        if good:
            dep, anchor = j, anch
            break
        if why in ("post_span", "post_count"):
            tail_unconfirmed = True
            break
        # pre-side failure (a transient near the start): keep looking
    if dep is None:
        # ---- rule C: a 2-5 reading elevated tail at the very end ---------
        k = na - 1
        tail = []
        while k >= 0 and len(tail) < 5 and ay[k] > base + math.log(1.3):
            tail.append(k)
            k -= 1
        tail.reverse()
        if 2 <= len(tail) <= 5 and k >= 0 and ay[k] <= base + math.log(1.15):
            mid = 0.5 * (at[k] + at[tail[0]])
            if t_last - mid < 7.0 and ay[tail[-1]] >= ay[tail[0]] + math.log(0.6):
                return "insufficient_data", None
        if tail_unconfirmed:
            return "insufficient_data", None
        return "no_change", None

    # ---- 5. shape ----------------------------------------------------------
    ref = base
    if dep >= 2:
        ref = _med(lb[dep - 2:dep])
    post = lb[dep:]
    peak = max(post)
    pw = [ay[j] for j in range(na)
          if at[j] >= tb[dep] and at[j] <= tb[dep] + 0.5 * (tb[-1] - tb[dep])]
    if len(pw) >= 4:
        peak = max(peak, _pct(pw, 0.85))
    end = _med(lb[-max(1, m // 5):])
    t_dep, t_end = tb[dep], tb[-1]
    cut = t_dep + 0.7 * (t_end - t_dep)
    late = [(tb[k], lb[k]) for k in range(dep, m) if tb[k] >= cut]
    rise_frac = 0.0
    if len(late) >= 2:
        fit = _linfit([p[0] for p in late], [math.exp(p[1]) for p in late])
        if fit is not None:
            rise_frac = fit[0] * (late[-1][0] - late[0][0]) / max(1e-12, math.exp(end))
    mid60 = None
    band = [lb[k] for k in range(dep, m)
            if t_dep + 0.4 * (t_end - t_dep) <= tb[k]
            <= t_dep + 0.8 * (t_end - t_dep)]
    if band:
        mid60 = _med(band)
    ratio60 = (math.exp(end - mid60) if mid60 is not None else 1.0)
    if peak - end > math.log(1.2) and end - base < math.log(1.5):
        shape = "spike_recovery"
    elif rise_frac > 0.15 or ratio60 > 1.2:
        shape = "sustained_rise"
    else:
        shape = "step_stable"

    # ---- 6. onset ----------------------------------------------------------
    if shape == "sustained_rise":
        # curve fitted to the post-departure levels, back to the local
        # pre-departure level (the rise starts from there, not from the
        # early baseline, which can sit a whole operating level lower)
        target60 = base + 0.6 * (end - base)
        fx = [tb[dep]]
        fy = [lb[dep]]
        for k in range(dep + 1, m):
            fx.append(tb[k])
            fy.append(lb[k])
            if lb[k] >= target60 and len(fx) >= 3:
                break
            if len(fx) >= 8:
                break
        fit = _linfit(fx, fy) if len(fx) >= 2 else None
        if fit is not None and fit[0] > 0.001:
            onset = (ref - fit[1]) / fit[0]
        else:
            onset = anchor
        onset = min(max(onset, t_dep - 12.0), t_dep + 2.0)
    else:
        if shape == "spike_recovery":
            post_lev = max(lb[dep:min(m, dep + 5)])
            frac = 0.5
        else:
            post_lev = max(lb[dep], _med(lb[dep:min(m, dep + 3)]))
            frac = 0.25
        thr = ref + frac * (post_lev - ref)
        onset = sustained_from(tb[dep] - 3.0 * w, thr)
        if onset is None:
            onset = anchor
    return shape, onset


def main():
    in_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    out_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    out_dir.mkdir(parents=True, exist_ok=True)
    for f in sorted(in_dir.glob("*.in")):
        label, onset = "insufficient_data", None
        try:
            d = json.loads(f.read_text(encoding="utf-8"))
            label, onset = classify(d["timestamps"], d["values"])
            if label in ("sustained_rise", "step_stable", "spike_recovery"):
                if onset is None:
                    onset = float(d["timestamps"][0])
                onset = min(max(float(onset), float(d["timestamps"][0])),
                            float(d["timestamps"][-1]))
            else:
                onset = None
        except Exception:
            label, onset = "insufficient_data", None
        (out_dir / (f.stem + ".out")).write_text(
            json.dumps({"label": label, "onset_time": onset},
                       ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
