"""Engine 16 — Logic back-test (own file: own state, own buttons e16:, own job; nothing imported from any other engine).

What it does: takes the chart-reading logics (exhaustion reversal, fake-breakout trap, continuation after a rest) written as
NUMBER RULES on candle open/close, runs them over the stored M1 candles (Real or OTC, read-only, same source.py as every engine)
and reports: how many trades, wins (direct / MTG), losses, doji, win % / loss %, accuracy, longest loss run, UP vs DOWN,
and a first-half vs second-half stability check.

Rules (all use ONLY open/close of the tf-candles; "avg" = mean body of the previous 20 candles; K = the "big candle" multiplier):
  L1 Exhaustion reversal  : >= 5 of the last 8 candles go the trend way and the net move is the trend way, one of them is a big push
                            (body >= K*avg), the last 2 candles are small (body <= 0.8*avg), then a confirmation candle the other way
                            (body >= 0.5*avg)  ->  enter the OTHER way (against the trend) on the next candle.
  L2 Fake-breakout trap   : a big candle (>= K*avg) closes beyond the zone (lowest / highest body of the previous 20 candles); within the next
                            1-2 candles a confirmation candle comes back  ->  enter back (against the breakout).
  L3 Continuation / rest  : 3 strong candles one way (each >= 0.8*avg), then 1-2 opposite "rest" candles (total <= 70% of the push),
                            then a confirmation candle the push way  ->  enter WITH the trend.
Trade: next candle after the confirmation candle, in the signal direction; MTG k = up to k more candles (same rule as engine 3:
doji / missing candle = skipped, never a loss). One trade at a time per pair and logic (no overlapping trades).
"""
import asyncio
import csv
import datetime as dt
import html
import io
import logging
import math
import re
import time

import numpy as np
from telegram import BotCommand, InlineKeyboardButton as Btn, InlineKeyboardMarkup as Markup
from telegram.error import BadRequest
from telegram.ext import ApplicationHandlerStop, CallbackQueryHandler, CommandHandler, MessageHandler, filters

import pairs
import tidy
import source

log = logging.getLogger("engine16")
BDT = pairs.BDT
OFF = 6 * 3600                       # UTC+6
MAX_DAYS = 365
WAIT_SECS = 900                      # a ✏️ prompt that nobody answers expires after 15 minutes
D = {}                               # injected by register(): send, allowed, deny, lock, bot

# ---- the numbers of the rules (see the docstring) ----
AVG_N = 20          # "avg" = mean body of the previous 20 candles
SMALL = 0.8         # small candle  : body <= SMALL * avg
CONF = 0.5          # confirmation  : body >= CONF * avg
STRONG = 0.8        # L3 push candle: body >= STRONG * avg
RETRACE = 0.7       # L3 rest       : total rest body <= RETRACE * total push body
TREND_WIN = 8       # L1 trend window (candles)
TREND_MIN = 5       # L1 candles of the trend way inside the window
ZONE_N = 20         # L2 zone = lowest / highest body of the previous 20 candles
PAYOUT = 85         # only used for the "break-even" line of the no-MTG result
SMALL_N = 30        # fewer trades than this = too few to trust

MTG_LB = {0: "নন-MTG", 1: "MTG1", 2: "MTG2", 3: "MTG3"}
LOGICS = {
    "L1": dict(btn="L1 ক্লান্তি", name="L1 · রিভার্সাল: ক্লান্তি"),
    "L2": dict(btn="L2 ফেক-ব্রেক", name="L2 · রিভার্সাল: ফেক ব্রেকআউট"),
    "L3": dict(btn="L3 বিশ্রাম", name="L3 · কন্টিনিউয়েশন: বিশ্রামের পর"),
}
SIDE_LB = {"both": "↕️ UP + DOWN", "up": "📈 শুধু UP", "down": "📉 শুধু DOWN"}
BIGS = (1.2, 1.5, 2.0)
TF_PRESETS = (1, 3, 5)
MONTH_PRESETS = (3, 5, 6)

# wait: False | "tf" | "months"
E = dict(mkt="real", tf=1, months=3, mtg=[1], logics=["L1", "L2", "L3"], side="both", big=1.5, pairs=[], page="main",
         wait=False, wait_at=0.0, detail=True, csv=True, running=False, stop=False)


# ---------------------------------------------------------------- small helpers
def _digits(s):
    return (s or "").translate(str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789"))


def _tick(on, label):
    return ("✅ " if on else "") + label


PERIOD_DAYS = {1: 30, 2: 60, 3: 90, 6: 180, 12: 365}


def period_days(months):
    return PERIOD_DAYS.get(months) or max(1, int(round(months * 30)))


def months_label(months):
    d = period_days(months)
    if d == 365:
        return "1Y"
    if d % 30 == 0 and d != 360:
        return "%dM" % (d // 30)
    return "%d দিন" % d


def parse_period(txt):
    """'4' / '4M' = months, '45D' / '45 দিন' = days, '1Y' = year  ->  months (number) or None."""
    t = txt.strip().lower().replace(" ", "")
    m = re.fullmatch(r"(\d+(?:\.\d+)?)(d|day|days|দিন|m|mo|month|months|মাস|y|yr|year|years|বছর)?", t)
    if not m:
        return None
    n, unit = float(m.group(1)), (m.group(2) or "m")
    if unit.startswith(("d", "দ")):
        days = n
    elif unit.startswith(("y", "ব")):
        days = n * 365
    else:
        days = n * 30
    days = int(round(days))
    if days < 1 or days > MAX_DAYS:
        return None
    if days == 365:
        return 12
    return days // 30 if days % 30 == 0 else days / 30.0


def data_missing(plist):
    if any(not pairs.is_otc(p) for p in plist) and not source.enabled():
        return "DATABASE_URL_1/2/3 সেট করা নেই (রিয়েল মার্কেটের ক্যান্ডেল ডেটাবেজ)।"
    if any(pairs.is_otc(p) for p in plist) and not source.otc_enabled():
        return "OTC_DATABASE_URL_1/2/3 সেট করা নেই (OTC মার্কেটের ক্যান্ডেল ডেটাবেজ)।"
    return None


def hours_mask(pair):
    """Entry hours (BDT): real market 12:00-23:59, OTC round the clock. -> bool array (24,)"""
    m = np.zeros(24, bool)
    m[(list(range(24)) if pairs.is_otc(pair) else list(range(12, 24)))] = True
    return m


# ---------------------------------------------------------------- 1) candles + features (pure numpy)
def tf_candles(ts, o, c, tf):
    """M1 rows (unix sec, open, close) -> (local start seconds, open, close) of tf-minute candles.
    A tf>1 candle needs all its tf one-minute candles (otherwise it is missing, never guessed)."""
    loc = np.asarray(ts, np.int64) + OFF
    o = np.asarray(o, np.float64)
    c = np.asarray(c, np.float64)
    if len(loc) == 0:
        return loc, o, c
    if tf == 1:
        return loc - loc % 60, o, c
    b = loc // (60 * tf)
    chg = np.flatnonzero(np.diff(b)) + 1
    first = np.concatenate(([0], chg))
    last = np.concatenate((chg - 1, [len(b) - 1]))
    ok = ((last - first + 1) == tf) & ((loc[last] - loc[first]) == (tf - 1) * 60)
    first, last = first[ok], last[ok]
    return b[first] * 60 * tf, o[first], c[last]


def _sh(a, k):
    """out[i] = a[i-k] (0 / False before)."""
    out = np.zeros_like(a)
    if k < len(a):
        out[k:] = a[:len(a) - k]
    return out


def _roll(x, lo, hi, fn):
    """out[i] = fn(x[i-lo .. i-hi]) (window of lo-hi+1 candles that ends hi candles before i); NaN where it does not fit."""
    n = len(x)
    out = np.full(n, np.nan)
    L = lo - hi + 1
    if n > lo and n >= L:
        w = fn(np.lib.stride_tricks.sliding_window_view(x, L), axis=1)      # w[s] = fn(x[s .. s+L-1])
        out[lo:] = w[:n - lo]
    return out


def _features(st, op, cl, step):
    n = len(st)
    d = np.sign(cl - op).astype(np.int8)
    body = np.abs(cl - op)
    avg = np.full(n, np.nan)
    if n > AVG_N:
        cs = np.concatenate(([0.0], np.cumsum(body)))
        avg[AVG_N:] = (cs[AVG_N:n] - cs[0:n - AVG_N]) / AVG_N      # mean of body[i-20 .. i-1]
    avg[avg <= 0] = np.nan
    idx = np.arange(n)
    adj = np.zeros(n, bool)
    adj[1:] = (st[1:] - st[:-1]) == step
    last_reset = np.maximum.accumulate(np.where(adj, 0, idx))
    run = idx - last_reset + 1                                     # consecutive candles (no gap) ending at i
    return dict(d=d, body=body, avg=avg, run=run, op=op, cl=cl)


# ---------------------------------------------------------------- 2) the three logics.  Each returns a bool array: True at the
# CONFIRMATION candle i; the trade is the next candle, direction s (+1 UP / -1 DOWN).
def sig_l1(F, s, big):
    d, body, avg, run, op, cl = F["d"], F["body"], F["avg"], F["run"], F["op"], F["cl"]
    trend = (d == -s).astype(np.float64)                                 # candle of the trend way (UP signal -> falling candle)
    cnt = _roll(trend, TREND_WIN, 1, np.sum)                             # candles i-8 .. i-1
    net = (s * (_sh(cl, 1) - _sh(op, TREND_WIN))) < 0                    # price moved the trend way over the window
    push = _roll(body, TREND_WIN, 3, np.max)                             # candles i-8 .. i-3 (before the 2 weak ones)
    weak = (_sh(body, 1) <= SMALL * avg) & (_sh(body, 2) <= SMALL * avg)
    conf = (d == s) & (body >= CONF * avg)
    return (cnt >= TREND_MIN) & net & (push >= big * avg) & weak & conf & (run >= TREND_WIN + 1)


def sig_l2(F, s, big):
    d, body, avg, run, op, cl = F["d"], F["body"], F["avg"], F["run"], F["op"], F["cl"]
    lo_b, hi_b = np.minimum(op, cl), np.maximum(op, cl)
    n = len(d)
    zone = np.full(n, np.nan)
    if n > ZONE_N:
        view = np.lib.stride_tricks.sliding_window_view(lo_b if s == 1 else hi_b, ZONE_N)
        w = view.min(axis=1) if s == 1 else view.max(axis=1)
        zone[ZONE_N:] = w[:n - ZONE_N]                                   # zone of candle k = its previous 20 candles
    if s == 1:
        brk = (d == -1) & (body >= big * avg) & (cl < zone)              # big falling candle closes below the zone
    else:
        brk = (d == 1) & (body >= big * avg) & (cl > zone)               # big rising candle closes above the zone
    small = body <= SMALL * avg
    conf = (d == s) & (body >= CONF * avg)
    return conf & (_sh(brk, 1) | (_sh(brk, 2) & _sh(small, 1))) & (run >= ZONE_N + 3)


def sig_l3(F, s, big):                                                   # `big` is not used by L3
    d, body, avg, run = F["d"], F["body"], F["avg"], F["run"]
    strong = (d == s) & (body >= STRONG * avg)
    conf = (d == s) & (body >= CONF * avg)
    push1 = _sh(strong, 4) & _sh(strong, 3) & _sh(strong, 2)
    sum1 = _sh(body, 4) + _sh(body, 3) + _sh(body, 2)
    rest1 = (_sh(d, 1) == -s) & (_sh(body, 1) <= RETRACE * sum1)
    push2 = _sh(strong, 5) & _sh(strong, 4) & _sh(strong, 3)
    sum2 = _sh(body, 5) + _sh(body, 4) + _sh(body, 3)
    rest2 = (_sh(d, 2) == -s) & (_sh(d, 1) == -s) & ((_sh(body, 2) + _sh(body, 1)) <= RETRACE * sum2)
    return conf & ((push1 & rest1) | (push2 & rest2)) & (run >= 6)


SIG = {"L1": sig_l1, "L2": sig_l2, "L3": sig_l3}


# ---------------------------------------------------------------- 3) trade outcome (engine 3 rule: doji / missing = skipped)
def outcomes(st, d, idx, sd, ks, step):
    """idx = confirmation candle index, sd = side (+1/-1) per signal; trade = candle idx+1, MTG steps = idx+2 ...
    -> {k: (out int8 [1 win, -1 loss, 0 skipped], lvl int8 [win step 0..k, -1 otherwise])}"""
    n, m = len(d), len(idx)
    alive = np.ones(m, bool)
    won = np.zeros(m, bool)
    lvl = np.full(m, -1, np.int8)
    res = {}
    for q in range(max(ks) + 1):
        pos = idx + 1 + q
        posc = np.minimum(pos, n - 1)
        ok = (pos < n) & ((st[posc] - st[idx]) == (q + 1) * step)
        x = d[posc]
        alive &= ok                                  # a missing candle -> skipped
        w = alive & (x == sd)
        won |= w
        lvl[w] = q
        alive &= ~w
        alive &= (x != 0)                            # doji -> skipped
        if q in ks:
            o_ = np.zeros(m, np.int8)
            o_[won] = 1
            o_[alive] = -1                           # still alive = every candle so far was against us
            res[q] = (o_, lvl.copy())
    return res


# ---------------------------------------------------------------- 4) the work for ONE pair
def load_pair(pair, st):
    """DB part (network only): the last N days of M1 candles, ending at the pair's last stored candle."""
    days_n = period_days(st["months"])
    b = source.bounds(pair)
    if not b or b[1] is None:
        return None
    first, last = int(b[0]), int(b[1])
    day0 = ((last + OFF) // 86400) * 86400 - OFF                     # 00:00 BDT of the day of the last candle
    start = day0 - (days_n - 1) * 86400
    ts, o, c = source.load_oc(pair, start - 86400, last + 120)       # one extra day = warm-up for the 20-candle average
    return dict(ts=ts, o=o, c=c, start=start, last=last, first=first)


def compute_pair(pair, st, data):
    out = dict(pair=pair, no_data=False, sigs={}, days=0.0, candles=0)
    if not data or len(data["ts"]) < 200:
        out["no_data"] = True
        return out
    tf = st["tf"]
    step = tf * 60
    tsc, op, cl = tf_candles(data["ts"], data["o"], data["c"], tf)
    n = len(tsc)
    if n < 100:
        out["no_data"] = True
        return out
    start_l, end_l = data["start"] + OFF, data["last"] + OFF
    mid_l = (start_l + end_l) // 2
    out["days"] = max(0.0, (end_l - max(start_l, data["first"] + OFF)) / 86400.0)
    out["candles"] = int((tsc >= start_l).sum())
    F = _features(tsc, op, cl, step)
    allowed = hours_mask(pair)
    sides = {"both": [1, -1], "up": [1], "down": [-1]}[st["side"]]
    ks = set(st["mtg"])
    kmax = max(ks)
    for L in st["logics"]:
        parts_i, parts_s = [], []
        for s in sides:
            ix = np.flatnonzero(SIG[L](F, s, st["big"]))
            parts_i.append(ix)
            parts_s.append(np.full(len(ix), s, np.int8))
        ix, sd = np.concatenate(parts_i), np.concatenate(parts_s)
        order = np.argsort(ix, kind="stable")
        ix, sd = ix[order], sd[order]
        ok = (ix + 1) < n
        ix, sd = ix[ok], sd[ok]
        j = ix + 1
        ok = ((tsc[j] - tsc[ix]) == step) & (tsc[j] >= start_l) & allowed[(tsc[j] % 86400) // 3600]
        ix, sd, j = ix[ok], sd[ok], j[ok]
        keep, last_end = [], -1                                      # one trade at a time: the next signal must come after the MTG steps
        for t, i in enumerate(ix.tolist()):
            if i > last_end:
                keep.append(t)
                last_end = i + 1 + kmax
        keep = np.asarray(keep, np.int64)
        ix, sd, j = ix[keep], sd[keep], j[keep]
        if len(ix) == 0:
            out["sigs"][L] = dict(lt=np.zeros(0, np.int64), side=np.zeros(0, np.int8), half=np.zeros(0, np.int8),
                                  res={k: (np.zeros(0, np.int8), np.zeros(0, np.int8)) for k in ks})
            continue
        out["sigs"][L] = dict(lt=tsc[j], side=sd, half=(tsc[j] >= mid_l).astype(np.int8),
                              res=outcomes(tsc, F["d"], ix, sd, ks, step))
    return out


# ---------------------------------------------------------------- 5) statistics + texts
def _streak(o):
    best = cur = 0
    for v in o.tolist():
        if v == -1:
            cur += 1
            best = max(best, cur)
        elif v == 1:
            cur = 0
    return best


def _wl(o):
    return int((o == 1).sum()), int((o == -1).sum())


def _pct(w, l):
    return "%.1f%%" % (100.0 * w / (w + l)) if (w + l) else "—"


def _wilson_lo(w, n, z=1.96):
    if n == 0:
        return 0.0
    p = w / n
    a = p + z * z / (2 * n)
    b = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return 100.0 * (a - b) / (1 + z * z / n)


def _fmt(n):
    return "{:,}".format(int(n))


def _pack(lines, limit=3900):
    out, cur = [], ""
    for ln in lines:
        if cur and len(cur) + len(ln) + 1 > limit:
            out.append(cur)
            cur = ln
        else:
            cur = (cur + "\n" + ln) if cur else ln
    if cur:
        out.append(cur)
    return out


def head_line(st):
    h = lambda x: html.escape(str(x), quote=False)          # noqa: E731
    return ("🧪 <b>ইঞ্জিন ১৬ — লজিক ব্যাকটেস্ট</b>\n"
            "🌍 মার্কেট: <b>%s</b> • ⏱ <b>%d মিনিট</b> • 🗓 <b>%s</b> • 💱 <b>%d পেয়ার</b>\n"
            "↕️ দিক: <b>%s</b> • 🔁 <b>%s</b> • বড় ক্যান্ডেল ≥ গড়ের <b>×%s</b>"
            % ("OTC" if st["mkt"] == "otc" else "রিয়েল", st["tf"], h(months_label(st["months"])), len(st["pairs"]),
               h(SIDE_LB[st["side"]].split(" ", 1)[1]), h(" + ".join(MTG_LB[k] for k in st["mtg"])), st["big"]))


def summary_texts(results, st):
    h = lambda x: html.escape(str(x), quote=False)          # noqa: E731
    ok = [r for r in results if not r["no_data"]]
    days = [r["days"] for r in ok]
    head = [head_line(st)]
    if ok:
        head.append("📅 ডেটা: গড়ে <b>%.0f দিন</b> (সর্বনিম্ন %.0f, সর্বোচ্চ %.0f) • মোট ক্যান্ডেল <b>%s</b>"
                    % (sum(days) / len(days), min(days), max(days), _fmt(sum(r["candles"] for r in ok))))
    nodata = [pairs.pretty(r["pair"]) for r in results if r["no_data"]]
    if nodata:
        head.append("⚠️ ডেটা নেই/কম: %s" % h(", ".join(nodata)))
    out = ["\n".join(head)]
    blocks, detail = [], []
    for L in st["logics"]:
        for k in st["mtg"]:
            tot = dict(w0=0, wm=0, l=0, sk=0, uw=0, ul=0, dw=0, dl=0, h1w=0, h1l=0, h2w=0, h2l=0)
            worst, per = (0, ""), []
            for r in ok:
                sg = r["sigs"].get(L)
                if not sg or len(sg["lt"]) == 0:
                    per.append((r["pair"], 0, 0, 0))
                    continue
                o, lv = sg["res"][k]
                w, l = _wl(o)
                tot["w0"] += int(((o == 1) & (lv == 0)).sum())
                tot["wm"] += int(((o == 1) & (lv >= 1)).sum())
                tot["l"] += l
                tot["sk"] += int((o == 0).sum())
                for key, sd in (("u", 1), ("d", -1)):
                    mk = sg["side"] == sd
                    a, b = _wl(o[mk])
                    tot[key + "w"] += a
                    tot[key + "l"] += b
                for key, hf in (("h1", 0), ("h2", 1)):
                    mk = sg["half"] == hf
                    a, b = _wl(o[mk])
                    tot[key + "w"] += a
                    tot[key + "l"] += b
                s_ = _streak(o)
                if s_ > worst[0]:
                    worst = (s_, pairs.pretty(r["pair"]))
                per.append((r["pair"], w, l, s_))
            W, Lo = tot["w0"] + tot["wm"], tot["l"]
            n = W + Lo
            ttl = "📌 <b>%s</b> — <b>%s</b>" % (h(LOGICS[L]["name"]), h(MTG_LB[k]))
            if n == 0:
                blocks.append(ttl + "\nকোনো সিগন্যাল পাওয়া যায়নি।")
                continue
            ln = [ttl,
                  "🔢 ট্রেড (উইন + লস): <b>%s</b>" % _fmt(n),
                  ("✅ উইন: <b>%s</b>" % _fmt(W)) + ((" — সরাসরি %s + MTG-তে %s" % (_fmt(tot["w0"]), _fmt(tot["wm"]))) if k else ""),
                  "❌ লস: <b>%s</b> (%.1f%%)" % (_fmt(Lo), 100.0 * Lo / n),
                  "⚪ ডোজি/মিসিং ক্যান্ডেলে বাদ: %s (উইন/লস কোনোটাই না)" % _fmt(tot["sk"]),
                  "🎯 অ্যাকুরেসি: <b>%s</b> (৯৫%% নিশ্চয়তায় নিম্নসীমা %.1f%%)" % (_pct(W, Lo), _wilson_lo(W, n)),
                  "↕️ UP %s (%s) • DOWN %s (%s)" % (_pct(tot["uw"], tot["ul"]), _fmt(tot["uw"] + tot["ul"]),
                                                    _pct(tot["dw"], tot["dl"]), _fmt(tot["dw"] + tot["dl"])),
                  "📉 সর্বোচ্চ পরপর লস: <b>%d</b>%s" % (worst[0], (" (%s)" % h(worst[1])) if worst[1] else ""),
                  "🔬 স্থিরতা: প্রথম অর্ধেক <b>%s</b> → শেষ অর্ধেক <b>%s</b>" % (_pct(tot["h1w"], tot["h1l"]), _pct(tot["h2w"], tot["h2l"]))]
            if k == 0:
                ln.append("⚖️ তুলনার জন্য ব্রেকইভেন (পেআউট %d%%): %.1f%%" % (PAYOUT, 100.0 * 100 / (100 + PAYOUT)))
            if n < SMALL_N:
                ln.append("⚠️ ট্রেড কম (%d-এর নিচে), এই ফলাফলে ভরসা কম।" % SMALL_N)
            blocks.append("\n".join(ln))
            if st["detail"]:
                rows = sorted(((p, w, l, s_) for p, w, l, s_ in per if w + l > 0), key=lambda x: (-(x[1] / (x[1] + x[2])), -(x[1] + x[2])))
                dl = ["━━━━━━━━━━━━", "💱 <b>পেয়ার ধরে</b> — %s — %s (অ্যাকুরেসি অনুযায়ী)" % (h(LOGICS[L]["name"]), h(MTG_LB[k]))]
                for p, w, l, s_ in rows:
                    dl.append("• %s — %sটা — ✅%d ❌%d — <b>%s</b> — পরপর লস %d%s"
                              % (h(pairs.pretty(p)), _fmt(w + l), w, l, _pct(w, l), s_, " ⚠️" if w + l < SMALL_N else ""))
                if not rows:
                    dl.append("কোনো পেয়ারে সিগন্যাল নেই।")
                detail.append("\n".join(dl))
    out += blocks
    out += detail
    notes = ["ℹ️ <b>কীভাবে পড়বে</b>",
             "<blockquote>• অ্যাকুরেসি = উইন ÷ (উইন + লস)। ডোজি বাদ।\n"
             "• MTG-তে অ্যাকুরেসি বেশি দেখায়, কারণ লস পরের ধাপের বড় বাজিতে ঢাকা পড়ে। তাই MTG-র লস-ধারা (পরপর লস) আলাদা করে দেখো।\n"
             "• \"নিম্নসীমা\" = ট্রেড কম হলে ভাগ্যে যতটা বাড়তি ভালো দেখাতে পারে, সেটা বাদ দিয়ে বাস্তব সর্বনিম্ন।\n"
             "• প্রথম অর্ধেক আর শেষ অর্ধেক অনেক আলাদা হলে ফলাফলটা স্থায়ী না।\n"
             "• একসাথে অনেক লজিক/পেয়ার/সেটিং চালিয়ে সেরাটা বেছে নিলে সেটা ভাগ্যের ফল হতে পারে। সেরাটা আলাদা সময়ে আবার ডেমোতে যাচাই করো।\n"
             "• শুধু ওপেন-ক্লোজ ব্যবহার হয়েছে, উইক (ছায়া) ধরা হয়নি।"
             + ("\n• OTC দাম ব্রোকারের নিজের বানানো, আসল মার্কেটের লিকুইডিটি এখানে নাও থাকতে পারে।" if st["mkt"] == "otc" else "")
             + "</blockquote>"]
    out.append("\n".join(notes))
    final = []
    for t in out:
        final += _pack(t.split("\n"))
    return final


def make_csv(results, st):
    side_n = {1: "UP", -1: "DOWN"}
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["logic", "pair", "date", "time_BDT", "side"] + ["result_%s" % MTG_LB[k] for k in st["mtg"]])
    rows = []
    for r in results:
        if r["no_data"]:
            continue
        for L, sg in r["sigs"].items():
            for i in range(len(sg["lt"])):
                t = dt.datetime.fromtimestamp(int(sg["lt"][i]), dt.timezone.utc)      # lt is already local (UTC+6) seconds
                cells = []
                for k in st["mtg"]:
                    o, lv = sg["res"][k]
                    v = int(o[i])
                    cells.append("LOSS" if v == -1 else ("SKIP" if v == 0 else ("WIN" if int(lv[i]) == 0 else "WIN_MTG%d" % int(lv[i]))))
                rows.append((int(sg["lt"][i]), [L, pairs.pretty(r["pair"]), t.strftime("%Y-%m-%d"), t.strftime("%H:%M"), side_n[int(sg["side"][i])]] + cells))
    for _, row in sorted(rows, key=lambda x: x[0]):
        w.writerow(row)
    return buf.getvalue().encode("utf-8-sig")


# ---------------------------------------------------------------- 6) settings screen
def e16_text():
    h = lambda x: html.escape(str(x), quote=False)          # noqa: E731
    ps = ", ".join(pairs.pretty(p) for p in E["pairs"]) or "বাছাই করোনি"
    mtg = " + ".join(MTG_LB[v] for v in sorted(E["mtg"])) or "বাছাই করোনি"
    lg = ", ".join(LOGICS[x]["btn"] for x in LOGICS if x in E["logics"]) or "বাছাই করোনি"
    files = " + ".join(x for x, f in (("পেয়ার ধরে তালিকা", E["detail"]), ("CSV ফাইল", E["csv"])) if f) or "শুধু মূল সারাংশ"
    otc = E["mkt"] == "otc"
    lines = [
        "🧪 <b>ইঞ্জিন ১৬ — লজিক ব্যাকটেস্ট</b>",
        "%s",
        "📖 <b>এটা কী করে</b>",
        "<blockquote>ছবির লজিকগুলোকে সংখ্যার নিয়মে বদলে ডেটাবেজের পুরনো ক্যান্ডেলে চালায়। দেখায় কয়টা ট্রেড হতো, কয়টা উইন, কয়টা লস, কত %, অ্যাকুরেসি কত।\n\n"
        "<b>গড়</b> = আগের ২০ ক্যান্ডেলের গড় বডি। <b>K</b> = বড় ক্যান্ডেলের গুণক।\n\n"
        "<b>L1 ক্লান্তি</b>: আগের ৮ ক্যান্ডেলের ৫টা+ এক দিকে, ভেতরে একটা বড় ধাক্কা (≥ গড় × K), শেষ ২ ক্যান্ডেল ছোট (≤ গড় × ০.৮), তারপর উল্টো দিকের কনফার্মেশন ক্যান্ডেল (≥ গড় × ০.৫) → পরের ক্যান্ডেলে <b>উল্টো দিকে</b> এন্ট্রি।\n\n"
        "<b>L2 ফেক-ব্রেক</b>: শেষ ২০ ক্যান্ডেলের জোন ভেঙে বড় ক্যান্ডেল (≥ গড় × K) বন্ধ হয়, ১–২ ক্যান্ডেলের মধ্যে উল্টো কনফার্মেশন → <b>ব্রেকের উল্টো দিকে</b> এন্ট্রি।\n\n"
        "<b>L3 বিশ্রাম</b>: ৩টা শক্তিশালী ক্যান্ডেল (≥ গড় × ০.৮) → ১–২টা উল্টো বিশ্রাম ক্যান্ডেল (মোট ≤ ধাক্কার ৭০%) → ট্রেন্ডের দিকে কনফার্মেশন → <b>ট্রেন্ডের দিকে</b> এন্ট্রি (K এখানে লাগে না)।\n\n"
        "ট্রেড = কনফার্মেশনের পরের ক্যান্ডেল। এক পেয়ারে একসাথে একটাই ট্রেড (MTG-র ধাপ শেষ না হলে নতুন সিগন্যাল ধরা হয় না)। ডোজি = বাদ, লস না।</blockquote>",
        "%s",
        "⚙️ <b>টেস্ট সেটিং</b>",
        "⏱ টাইম ফ্রেম: <b>%d মিনিট</b>" % E["tf"],
        "🗓 সময়কাল: <b>%s</b> (ডেটাবেজের শেষ ক্যান্ডেল থেকে পিছনে)" % h(months_label(E["months"])),
        "🔁 MTG: <b>%s</b>" % h(mtg),
        "🧩 লজিক: <b>%s</b>" % h(lg),
        "↕️ দিক: <b>%s</b>" % h(SIDE_LB[E["side"]]),
        "📏 বড় ক্যান্ডেল (K): <b>গড় × %s</b>" % E["big"],
        "📎 সাথে পাঠাবে: <b>%s</b>" % h(files),
        "💱 পেয়ার: <b>%s</b>" % h(ps),
        "%s",
        "🌍 <b>মার্কেট সেটিং</b>",
        ("🧪 মার্কেট: <b>OTC</b>\n🕛 সময়: <b>পুরো ২৪ ঘণ্টা (০০:০০ – ২৩:৫৯)</b>" if otc else
         "🟢 মার্কেট: <b>রিয়েল</b>\n🕛 সময়: <b>দুপুর ১২:০০ – ২৩:৫৯ (BDT)</b>"),
        "%s",
        "ℹ️ <i>শুধু ওপেন-ক্লোজ দিয়ে হিসাব (উইক ধরা হয় না)। সময় UTC+6।</i>"]
    bars = iter(["🟩" * 9, "🟦" * 9, "🟧" * 9, "🟩" * 9])
    out = [next(bars) if ln == "%s" else ln for ln in lines]
    if E["running"]:
        out += ["", "⏳ <b>একটা টেস্ট চলছে।</b>"]
    return "\n".join(out)


def e16_kb():
    if E["page"] == "pairs":
        rows, cur = [], []
        for p in pairs.plist(E["mkt"]):
            cur.append(Btn(_tick(p in E["pairs"], pairs.pretty(p)), callback_data="e16:tp:%s" % p))
            if len(cur) == 3:
                rows.append(cur)
                cur = []
        if cur:
            rows.append(cur)
        rows.append([Btn("সব পেয়ার", callback_data="e16:pall:0"), Btn("পরিষ্কার", callback_data="e16:pclr:0"), Btn("⬅️ ফিরে", callback_data="e16:pg:main")])
        return Markup(rows)
    return Markup([
        [Btn(_tick(E["mkt"] == v, lb), callback_data="e16:mk:%s" % v) for v, lb in (("real", "🌍 রিয়েল মার্কেট"), ("otc", "🧪 OTC মার্কেট"))],
        [Btn(_tick(E["tf"] == v, "%d মিনিট" % v), callback_data="e16:tf:%d" % v) for v in TF_PRESETS]
        + [Btn(_tick(E["tf"] not in TF_PRESETS, "✏️ %d মিনিট" % E["tf"] if E["tf"] not in TF_PRESETS else "✏️"), callback_data="e16:tf:custom")],
        [Btn(_tick(E["months"] == v, "%dM" % v), callback_data="e16:mo:%d" % v) for v in MONTH_PRESETS]
        + [Btn(_tick(E["months"] not in MONTH_PRESETS, "✏️ " + months_label(E["months"]) if E["months"] not in MONTH_PRESETS else "✏️"), callback_data="e16:mo:custom")],
        [Btn(_tick(v in E["mtg"], lb), callback_data="e16:mtg:%d" % v) for v, lb in MTG_LB.items()],
        [Btn(_tick(k in E["logics"], v["btn"]), callback_data="e16:lg:%s" % k) for k, v in LOGICS.items()],
        [Btn(_tick(E["side"] == v, lb), callback_data="e16:sd:%s" % v) for v, lb in SIDE_LB.items()],
        [Btn(_tick(E["big"] == v, "বড় ×%s" % v), callback_data="e16:big:%s" % v) for v in BIGS],
        [Btn(_tick(E["detail"], "💱 পেয়ার ধরে"), callback_data="e16:dt:0"), Btn(_tick(E["csv"], "📊 CSV"), callback_data="e16:csv:0")],
        [Btn("💱 পেয়ার (%d)" % len(E["pairs"]), callback_data="e16:pg:pairs")],
        [Btn("⏹ বন্ধ করো", callback_data="e16:stop:0") if E["running"] else Btn("▶️ চালাও", callback_data="e16:run:0")]])


# ---------------------------------------------------------------- 7) the job
async def _job(chat_id, st):
    send = D["send"]
    E["running"], E["stop"] = True, False
    kb_stop = Markup([[Btn("⏹ বন্ধ করো", callback_data="e16:stop:0")]])
    prog = None
    loads = {}
    try:
        prog = await send(chat_id, "⏳ ইঞ্জিন ১৬: লজিক ব্যাকটেস্ট শুরু…", reply_markup=kb_stop)
        results = []
        async with D["lock"]:
            plist = list(st["pairs"])
            PRE = 3                                     # DB loads run ahead while the CPU part of the current pair runs
            for j in range(min(PRE, len(plist))):
                loads[j] = asyncio.create_task(asyncio.to_thread(load_pair, plist[j], st))
            for i, p in enumerate(plist):
                if E["stop"]:
                    break
                try:
                    data = await loads.pop(i)
                except Exception as e:  # noqa
                    log.warning("engine16 load %s failed: %s", p, e)
                    data = None
                nxt = i + PRE
                if nxt < len(plist):
                    loads[nxt] = asyncio.create_task(asyncio.to_thread(load_pair, plist[nxt], st))
                results.append(await asyncio.to_thread(compute_pair, p, st, data))
                data = None
                if prog:
                    try:
                        await prog.edit_text("⏳ ইঞ্জিন ১৬: %d/%d পেয়ার শেষ" % (i + 1, len(plist)), reply_markup=kb_stop)
                    except Exception:  # noqa
                        pass
        for t_ in list(loads.values()):
            t_.cancel()
        if E["stop"]:
            return await send(chat_id, "⏹ ইঞ্জিন ১৬ বন্ধ করা হয়েছে।")
        for t in summary_texts(results, st):
            await send(chat_id, t, parse_mode="HTML")
        if st["csv"] and any(len(sg["lt"]) for r in results if not r["no_data"] for sg in r["sigs"].values()):
            bio = io.BytesIO(make_csv(results, st))
            bio.name = "engine16_%s.csv" % dt.datetime.now(BDT).strftime("%Y%m%d_%H%M")
            try:
                await D["bot"]().send_document(chat_id, bio, caption="প্রতিটা সিগন্যালের লজিক, পেয়ার, সময়, দিক ও রেজাল্ট")
            except Exception:  # noqa
                log.exception("engine16 csv failed")
        if prog:
            try:
                await prog.delete()
            except Exception:  # noqa
                pass
    except asyncio.CancelledError:
        for t_ in list(loads.values()):
            t_.cancel()
        raise
    except Exception as e:  # noqa
        log.exception("engine16 failed")
        await send(chat_id, "❌ ইঞ্জিন ১৬ হয়নি: %s" % e)
    finally:
        E["running"] = False


# ---------------------------------------------------------------- 8) Telegram glue
async def cmd_engine16(update, ctx):
    if not D["allowed"](update):
        return await D["deny"](update)
    only = [p for p in (pairs.norm(t) for a in (ctx.args or []) for t in a.replace(",", " ").split()) if p]
    if only:
        E["pairs"] = list(dict.fromkeys(only))
        E["mkt"] = "otc" if pairs.is_otc(only[0]) else "real"
    E["page"], E["wait"] = "main", False
    await update.effective_message.reply_text(e16_text(), reply_markup=e16_kb(), parse_mode="HTML")


def _ask(key):
    return {"tf": "✏️ টাইম ফ্রেম কত মিনিট চাও লেখো (যেমন: 2, 3, 4, 5, 10, 15)।\nসংখ্যাটা ৬০-কে ভাগ করতে পারে এমন হতে হবে।",
            "months": "✏️ কত দিনের ব্যাকটেস্ট চাও লেখো:\n• মাস: 7 অথবা 7M\n• দিন: 45D\n• বছর: 1Y\n(সর্বোচ্চ %d দিন)" % MAX_DAYS}[key]


async def on_cb(update, ctx):
    q = update.callback_query
    if not D["allowed"](update):
        return await q.answer("অনুমতি নেই", show_alert=True)
    parts = q.data.split(":")
    key, val = parts[1], parts[2]
    if key == "stop":
        if not E["running"]:
            return await q.answer("কিছু চলছে না")
        E["stop"] = True
        return await q.answer("বন্ধ করছি…")
    if key == "run":
        if E["running"]:
            return await q.answer("একটা টেস্ট চলছে। শেষ হলে চাপো।", show_alert=True)
        if not E["pairs"]:
            return await q.answer("আগে অন্তত একটা পেয়ার বাছো", show_alert=True)
        miss = data_missing(E["pairs"])
        if miss:
            return await q.answer(miss, show_alert=True)
        if not E["mtg"]:
            return await q.answer("অন্তত একটা MTG অপশন বাছো", show_alert=True)
        if not E["logics"]:
            return await q.answer("অন্তত একটা লজিক বাছো", show_alert=True)
        if D["lock"].locked():
            return await q.answer("একটা স্ক্যান চলছে, শেষ হলে চাপো।", show_alert=True)
        await q.answer("শুরু হচ্ছে…")
        st = dict(E)
        st["mtg"], st["pairs"], st["logics"] = sorted(E["mtg"]), list(E["pairs"]), [x for x in LOGICS if x in E["logics"]]
        E["wait"] = False
        ctx.application.bot_data["engine16_job"] = asyncio.create_task(_job(q.message.chat_id, st))
        return
    await q.answer()
    if key == "mk":
        E["mkt"] = "otc" if val == "otc" else "real"
        E["pairs"] = []
        E["page"] = "main"
        E["wait"] = False
    elif key == "pg":
        E["page"] = val
    elif key in ("tf", "mo") and val == "custom":
        E["wait"], E["wait_at"] = {"tf": "tf", "mo": "months"}[key], time.time()
        await tidy.ask(q, E, _ask(E["wait"]))
        return
    elif key == "tf":
        E["wait"], E["tf"] = False, int(val)
    elif key == "mo":
        E["wait"], E["months"] = False, int(val)
    elif key == "mtg":
        v = int(val)
        E["mtg"] = [x for x in E["mtg"] if x != v] if v in E["mtg"] else sorted(E["mtg"] + [v])
    elif key == "lg":
        E["logics"] = [x for x in E["logics"] if x != val] if val in E["logics"] else [x for x in LOGICS if x in E["logics"] or x == val]
    elif key == "sd" and val in SIDE_LB:
        E["side"] = val
    elif key == "big" and float(val) in BIGS:
        E["big"] = float(val)
    elif key == "dt":
        E["detail"] = not E["detail"]
    elif key == "csv":
        E["csv"] = not E["csv"]
    elif key == "tp":
        E["pairs"] = [p for p in E["pairs"] if p != val] if val in E["pairs"] else E["pairs"] + [val]
    elif key == "pall":
        E["pairs"] = list(pairs.plist(E["mkt"]))
    elif key == "pclr":
        E["pairs"] = []
    try:
        await q.edit_message_text(e16_text(), reply_markup=e16_kb(), parse_mode="HTML")
    except BadRequest:
        pass


async def on_text(update, ctx):
    """Group -15 handler: eats a message only while a ✏️ prompt of /engine16 waits for its answer, otherwise lets everything else run."""
    w = E["wait"]
    if not w:
        return
    if time.time() - E["wait_at"] > WAIT_SECS:
        E["wait"] = False
        return
    if not D["allowed"](update):
        return
    msg = update.effective_message
    txt = _digits(msg.text or "").strip()
    if w == "tf":
        t = txt.lower().replace("মিনিট", "").replace("min", "").replace("m", "").strip()
        if not t.isdigit() or not (1 <= int(t) <= 30) or 60 % int(t):
            await tidy.err(msg, E, "বুঝিনি। এমন একটা সংখ্যা লেখো যেটা ৬০-কে ভাগ করে: 1, 2, 3, 4, 5, 6, 10, 12, 15, 20, 30")
            raise ApplicationHandlerStop
        E["tf"] = int(t)
    else:
        months = parse_period(txt)
        if months is None:
            await tidy.err(msg, E, "বুঝিনি। এভাবে লেখো: 7 / 7M / 45D / 1Y (১–%d দিনের মধ্যে)" % MAX_DAYS)
            raise ApplicationHandlerStop
        E["months"] = months
    E["wait"], E["page"] = False, "main"
    await tidy.finish(msg, E, e16_text(), e16_kb(), "HTML")
    raise ApplicationHandlerStop


async def _clear_wait(update, ctx):
    """Another engine's command / button was used: forget a pending ✏️ prompt of /engine16 (does not stop the other handler)."""
    E["wait"] = False
    await tidy.drop(ctx.bot, E)


def register(app, send, allowed, deny, lock, bot_getter):
    """Called once from bot.py main(): own command (/engine16), callbacks and text handler — nothing existing is changed."""
    D.update(send=send, allowed=allowed, deny=deny, lock=lock, bot=bot_getter)
    app.add_handler(CommandHandler("engine16", cmd_engine16))
    app.add_handler(CallbackQueryHandler(on_cb, pattern=r"^e16:"))
    # Own handler groups (-14 / -15): python-telegram-bot runs only ONE handler per group, so the group must not be shared with another engine.
    app.add_handler(CommandHandler(["engine3", "engine4", "engine6", "engine8", "engine9", "engine10", "engine11", "engine12", "engine13",
                                    "engine14", "engine15", "otctest", "realtest", "bugotcchecker", "mtgshift"], _clear_wait), group=-14)
    app.add_handler(CallbackQueryHandler(_clear_wait, pattern=r"^(e3|e4|e6|e8|e9|e10|e11|e12|e13|e14|e15|ot|rt|bo|ms):"), group=-14)
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text), group=-15)


COMMAND = BotCommand("engine16", "ইঞ্জিন ১৬: লজিক ব্যাকটেস্ট (ক্লান্তি / ফেক-ব্রেক / বিশ্রাম) — ট্রেড, উইন, লস, অ্যাকুরেসি")
