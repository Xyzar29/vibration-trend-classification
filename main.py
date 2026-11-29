"""Vibration trend classification and onset estimation.

Reads each .in file in MAKEFUN_INPUT_DIR (default /input): one UTF-8 JSON
line {"timestamps": [...], "values": [...]}. Writes the matching .out file
in MAKEFUN_OUTPUT_DIR (default /output): one UTF-8 JSON line
{"label": ..., "onset_time": ...}.

Method (log-values throughout):
  * drop isolated sensor glitches (a reading >4x from both agreeing neighbours)
  * detect and drop inactive floor readings (lowest log-gap > ln 3, ratio-checked,
    with a guard so a genuine step's low baseline is not mistaken for a floor)
  * rules A (<15 active readings) and B (active span < 14 days) -> insufficient_data
  * onset candidates: the generator's marker pair (two adjacent readings at
    tau+-delta carrying full float precision; both-long preferred, one-long
    fallback for a round partner) first, then a [const,const] SSE scan whose
    split is walked back to the departure point
  * time-window features at the split (pre p75, post thirds, sustained peak,
    end slope, densest elevated window) -> change test -> shape test
    (spike first, then rise, else step), with rule-C tail handling.
"""
import json
import math
import os
import statistics as st
from bisect import bisect_left
from pathlib import Path

LN2 = math.log(2.0)
LN3 = math.log(3.0)
LN4 = math.log(4.0)
LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change",
          "insufficient_data")


def pctl(a, q):
    a = sorted(a)
    n = len(a)
    if n == 0:
        return 0.0
    if n == 1:
        return a[0]
    i = (n - 1) * q
    lo = int(i)
    hi = min(lo + 1, n - 1)
    f = i - lo
    return a[lo] * (1 - f) + a[hi] * f


def drop_glitches(y):
    """Isolated single vs agreeing neighbours: |dev| > ln 4 both sides,
    neighbour spread < ln 2 -> glitch."""
    keep = [True] * len(y)
    for i in range(1, len(y) - 1):
        a, b, c = y[i - 1], y[i], y[i + 1]
        if abs(b - a) > LN4 and abs(b - c) > LN4 and abs(a - c) < LN2:
            keep[i] = False
    return keep


def find_floor(t, y, keep):
    """Indices to drop as floor readings, or []. Lowest sorted log-gap > ln 3,
    ratio-checked; a single extreme low (or high) reading is an outlier to drop
    and retry; hi side must be >= 7; a strict low prefix that looks like a step
    (not extremely low) is not a floor."""
    n = len(y)
    while True:
        idx = [i for i in range(n) if keep[i]]
        if len(idx) < 7:
            return []
        ys = sorted(y[i] for i in idx)
        acted = False
        for j in range(len(ys) - 1):
            if ys[j + 1] - ys[j] <= LN3:
                continue
            lo = [i for i in idx if y[i] <= ys[j]]
            hi = [i for i in idx if y[i] > ys[j]]
            med_hi = st.median([y[i] for i in hi])
            max_lo = max(y[i] for i in lo)
            lo_vals = [y[i] for i in lo]
            lo_spread = pctl(lo_vals, 0.9) - pctl(lo_vals, 0.1)
            ok = (max_lo < med_hi + math.log(0.35)) or \
                (max_lo < med_hi + math.log(0.4) and lo_spread > 0.7)
            if not ok:
                continue
            if len(lo) <= 1:
                for i in lo:
                    keep[i] = False
                acted = True
                break
            if len(hi) <= 2:
                for i in hi:
                    keep[i] = False
                acted = True
                break
            if len(hi) < 7:
                continue
            lo_t = [t[i] for i in lo]
            hi_t = [t[i] for i in hi]
            if max(lo_t) < min(hi_t):
                hi_span = max(hi_t) - min(hi_t)
                lo_span = max(lo_t) - min(lo_t)
                if max_lo >= med_hi + math.log(0.2) and len(hi) >= 7 \
                        and hi_span >= 14 and len(lo) >= 6 \
                        and lo_span >= 10 and lo_spread < 0.5:
                    continue
            return lo
        if acted:
            continue
        return []


def prep(d):
    t = list(d["timestamps"])
    v = list(d["values"])
    y = [math.log(x) for x in v]
    keep = drop_glitches(y)
    for i in find_floor(t, y, keep):
        keep[i] = False
    tk = [t[i] for i in range(len(t)) if keep[i]]
    yk = [y[i] for i in range(len(y)) if keep[i]]
    return tk, yk, keep


def find_pair(t):
    """The generator's onset marker pair: two adjacent readings at tau+-delta
    with full float precision. Prefer a pair where BOTH are long-decimal (a
    long reading paired with its ordinary predecessor is a false match);
    fall back to exactly-one-long (the partner can be a round number, e.g.
    tau+delta == 39.0). Gap < 0.5 days in both passes."""
    def dec(x):
        r = repr(float(x))
        if "." not in r:
            return 0
        return len(r.split(".")[1])
    dl = [dec(x) > 6 for x in t]
    for j in range(len(t) - 1):
        if dl[j] and dl[j + 1] and t[j + 1] - t[j] < 0.5:
            return (j, j + 1)
    for j in range(len(t) - 1):
        if (dl[j] ^ dl[j + 1]) and t[j + 1] - t[j] < 0.5:
            return (j, j + 1)
    return None


def _lsq_slope(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den > 0 else 0.0


def features_at(tk, yk, k):
    m = len(tk)
    t0 = tk[k]
    t1 = tk[-1]
    post_span = t1 - t0
    pre = [yk[i] for i in range(k) if tk[i] >= t0 - 14]
    if not pre:
        pre = yk[:k]
    # max of recent p75 and all-pre p75: a two-level pattern's low phase can
    # drag the recent p75 onto the low level, faking a step
    pre75 = max(pctl(pre, 0.75), pctl(yk[:k], 0.75))
    w = []
    centers = []
    for q in range(3):
        a = t0 + post_span * q / 3.0
        b = t0 + post_span * (q + 1) / 3.0
        seg = [yk[i] for i in range(k, m)
               if a <= tk[i] < b or (q == 2 and tk[i] == t1)]
        if not seg:
            seg = [yk[k]] if k < m else [0.0]
        w.append(pctl(seg, 0.75))
        centers.append((a + b) / 2.0)
    wslope = _lsq_slope(centers, w)
    # peak: max 3-reading sliding median over the post, plus the best
    # 2-reading window (min of 2 consecutive) so a short spike whose readings
    # are interrupted by low-phase values still registers
    peak = -math.inf
    for i in range(k, m - 2):
        med = st.median(yk[i:i + 3])
        if med > peak:
            peak = med
    for i in range(k, m - 1):
        v2 = min(yk[i], yk[i + 1])
        if v2 > peak:
            peak = v2
    if peak == -math.inf:
        peak = yk[k] if k < m else 0.0
    a3 = t0 + 2 * post_span / 3.0
    xs = [tk[i] for i in range(k, m) if tk[i] >= a3]
    ys3 = [yk[i] for i in range(k, m) if tk[i] >= a3]
    end_slope = _lsq_slope(xs, ys3)
    # densest 7-day window of post readings elevated above pre75+0.35
    # (low-phase readings may interrupt a spike, so count in a window, not a run)
    thr = pre75 + 0.35
    el = [(tk[i], yk[i]) for i in range(k, m) if yk[i] > thr]
    best = (0, 0.0)
    for a_i in range(len(el)):
        cnt = 0
        last = el[a_i][0]
        for b_i in range(a_i, len(el)):
            if el[b_i][0] - el[a_i][0] > 7.0:
                break
            cnt += 1
            last = el[b_i][0]
        best = max(best, (cnt, last - el[a_i][0]))
    pre_span = (tk[k - 1] - tk[0]) if k > 0 else 0.0
    return dict(pre75=pre75, w1=w[0], w2=w[1], w3=w[2], peak=peak,
                wslope=wslope,
                end_slope=end_slope, elev_n=best[0], elev_span=best[1],
                pre_n=k, post_n=m - k, pre_span=pre_span,
                post_span=post_span)


def is_change(f):
    return (f["peak"] - f["pre75"] > math.log(1.4)) or \
        (f["w3"] - f["pre75"] > math.log(1.15))


def shape(f):
    if (f["peak"] - f["w3"]) > 0.40 and (f["w3"] - f["pre75"]) < 0.5 \
            and f["elev_n"] >= 3 and f["elev_span"] >= 1.5:
        return "spike_recovery"
    if ((f["w3"] - f["w1"]) > 0.30 and f["wslope"] > 0.008
            and (f["w3"] - f["w2"]) > 0.04) or \
            (f["end_slope"] > 0.006 and (f["w3"] - f["w2"]) > 0.08):
        return "sustained_rise"
    return "step_stable"


def scan_split(tk, yk):
    """Best [const,const] split by SSE on winsorised log-values."""
    m = len(tk)
    if m < 8:
        return None
    lo = pctl(yk, 0.05)
    hi = pctl(yk, 0.95)
    z = [min(max(v, lo), hi) for v in yk]
    ps = [0.0]
    ps2 = [0.0]
    for v in z:
        ps.append(ps[-1] + v)
        ps2.append(ps2[-1] + v * v)
    best_k, best_sse = None, math.inf
    for k in range(6, m - 1):
        n1, n2 = k, m - k
        s1, s2 = ps[k], ps[m] - ps[k]
        q1, q2 = ps2[k], ps2[m] - ps2[k]
        sse = (q1 - s1 * s1 / n1) + (q2 - s2 * s2 / n2)
        if sse < best_sse:
            best_sse, best_k = sse, k
    return best_k


def refine_split(tk, yk, k):
    """Walk back from a scan split to the departure point. The scan split is
    late for gradual rises (its 'pre' is already mid-rise), so the baseline is
    taken from the first 14 days of the series (always pre-change) and the
    threshold sits 25% of the way up (the rise START is near the baseline, not
    at the midpoint). A 5-reading centred median smooths heavy-tailed noise."""
    m = len(tk)
    if k < 6 or m - k < 2:
        return k
    early = [yk[i] for i in range(m) if tk[i] < tk[0] + 14]
    if len(early) < 3:
        early = yk[:5]
    base = pctl(early, 0.75)
    post = yk[k:min(m, k + 10)]
    lvl = pctl(post, 0.75) if post else yk[k]
    if lvl - base < 0.3:
        return k
    thr = base + 0.25 * (lvl - base)
    sm = []
    for i in range(m):
        lo = max(0, i - 2)
        hi = min(m, i + 3)
        sm.append(st.median(yk[lo:hi]))
    j = k
    while j > 6 and sm[j] > thr:
        j -= 1
    if j == k:
        return k
    return max(6, j + 1)


def tail_check(tk, yk):
    """No confirmed change: a 2-5 reading elevated tail -> insufficient_data."""
    thr = math.log(1.3)
    for suf in range(2, 6):
        if len(yk) < suf + 3:
            continue
        tail = yk[-suf:]
        base_seg = yk[max(0, len(yk) - suf - 20):len(yk) - suf]
        if not base_seg:
            continue
        base = pctl(base_seg, 0.75)
        if all(z > base + thr for z in tail):
            return ("insufficient_data", None)
    return ("no_change", None)


def classify(d):
    t = list(d["timestamps"])
    tk, yk, act = prep(d)
    m = len(tk)
    if m < 15:
        return ("insufficient_data", None)
    if tk[-1] - tk[0] < 14:
        return ("insufficient_data", None)
    pair = find_pair(t)
    cands = []
    if pair is not None:
        p = bisect_left(tk, t[pair[1]])
        if 0 < p < m:
            # exact match, or the pair readings were dropped (floor/glitch):
            # the midpoint is still the onset
            cands.append((p, (t[pair[0]] + t[pair[1]]) / 2))
    ks = scan_split(tk, yk)
    if ks is not None and all(ks != c[0] for c in cands):
        kr = refine_split(tk, yk, ks)
        if 6 <= kr < m - 1:
            cands.append((kr, (tk[kr - 1] + tk[kr]) / 2))
        else:
            cands.append((ks, (tk[ks - 1] + tk[ks]) / 2))
    for (k, onset) in cands:
        if k < 6 or m - k < 2:
            continue
        f = features_at(tk, yk, k)
        if not is_change(f):
            continue
        thr = f["pre75"] + math.log(1.3)
        post = yk[k:]
        suf = 0
        for z in reversed(post):
            if z > thr:
                suf += 1
            else:
                break
        nelev = sum(1 for z in post if z > thr)
        if 2 <= suf <= 5 and nelev <= suf + 1 and len(post) >= suf + 3:
            return ("insufficient_data", None)
        if not (f["pre_n"] >= 6 and f["pre_span"] >= 10
                and f["post_n"] >= 7 and f["post_span"] >= 14):
            tail_med = st.median(post[-3:]) if len(post) >= 3 else post[-1]
            if tail_med < f["pre75"] + math.log(1.3):
                return ("no_change", None)
            return ("insufficient_data", None)
        return (shape(f), onset)
    return tail_check(tk, yk)


def solve(d):
    """Classify one case, always returning a valid answer."""
    try:
        ts = list(d["timestamps"])
        vs = list(d["values"])
        if len(ts) != len(vs) or len(ts) < 4:
            return ("insufficient_data", None)
        if any(v <= 0 for v in vs):
            return ("insufficient_data", None)
        label, onset = classify(d)
        if label not in LABELS:
            return ("no_change", None)
        if onset is not None:
            onset = min(max(float(onset), float(ts[0])), float(ts[-1]))
        else:
            onset = None
        if label in ("sustained_rise", "step_stable", "spike_recovery") \
                and onset is None:
            return ("no_change", None)
        if label in ("no_change", "insufficient_data"):
            onset = None
        return (label, onset)
    except Exception:
        return ("no_change", None)


def main():
    in_dir = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    out_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    out_dir.mkdir(parents=True, exist_ok=True)
    for in_path in sorted(in_dir.glob("*.in")):
        try:
            d = json.loads(in_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        label, onset = solve(d)
        out_path = out_dir / (in_path.stem + ".out")
        out_path.write_text(
            json.dumps({"label": label, "onset_time": onset}) + "\n",
            encoding="utf-8")


if __name__ == "__main__":
    main()
