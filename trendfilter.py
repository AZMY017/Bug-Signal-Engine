"""Trend Filter — /trendfilter (own file; every engine and /mtgshift stay untouched, nothing is imported from them).

Idea: you forward a day list of /engine15 (or /engine14 ...: "📅 - 2026.11.14" + rows like "M1 EURNZD-OTC 03:02 BUY ✅").
The bot takes date, timeframe, pair, time and direction of every row (the pasted ✅/❌ is NOT trusted: the result is recomputed
from the candles stored in Neon, doji = win, MTG level by button), finds the MINOR TREND at the moment of every signal and
splits the signals into: with the trend / against the trend / range. Then it keeps only the signals of the chosen filter and
shows the list + a BEFORE / AFTER win-rate table.

Trend rules (only candles that were CLOSED before the signal's entry candle are used — no look-ahead):
  * swing high / swing low = a candle whose body top / body bottom is the highest / lowest of N candles on each side
    (N = swing strength, default 2). A swing is known only N candles later. The database keeps open+close only, so swings and
    breaks are BODY based (which is exactly "body দিয়ে ব্রেক").
  * a candle that CLOSES above the last swing high = higher high  -> UP trend (the swing low before it is the higher low)
    the UP trend lasts until a candle CLOSES below the last swing low (the higher low)  -> UP ends
  * a candle that CLOSES below the last swing low = lower low  -> DOWN trend
    the DOWN trend lasts until a candle CLOSES above the last swing high (the lower high) -> DOWN ends
  * when a trend ends the market is RANGE (default) until the next higher high (-> UP) / lower low (-> DOWN);
    button "সরাসরি উল্টো" makes it flip straight to the opposite trend instead.
  BUY with UP / PUT with DOWN = with the trend; BUY with DOWN / PUT with UP = against; RANGE = neither.
"""
import asyncio
import datetime as dt
import html
import io
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from telegram import BotCommand, InlineKeyboardButton as Btn, InlineKeyboardMarkup as Markup
from telegram.error import BadRequest
from telegram.ext import ApplicationHandlerStop, CallbackQueryHandler, CommandHandler, MessageHandler, filters

import pairs
import source

log = logging.getLogger("trendfilter")
ARM_SECS = 43200                # forwarded lists are read for 12 hours after /trendfilter (or until ⏹ / another engine is used)
PROMPT_SECS = 1.5               # after a burst of forwarded messages: wait this long, then ask 'finished?'
CACHE_TTL, CACHE_MAX = 600, 40
LOOK_CANDLES = 300              # trend candles read before the first day (warm-up of the trend)
SUP = {1: "¹", 2: "²", 3: "³"}
SUP_REV = {"¹": 1, "²": 2, "³": 3}
MTG_LB = {0: "নন-MTG", 1: "MTG1", 2: "MTG2", 3: "MTG3"}
TTF_LB = {0: "সিগন্যালের সমান", 1: "M1", 5: "M5", 15: "M15"}
N_LB = (1, 2, 3, 5)
BRK_LB = {"range": "রেঞ্জ", "flip": "সরাসরি উল্টো"}
FLT_LB = {"with": "📈 পক্ষে", "against": "📉 বিপক্ষে", "range": "↔️ শুধু রেঞ্জ", "with_range": "📈+↔️ পক্ষে+রেঞ্জ", "against_range": "📉+↔️ বিপক্ষে+রেঞ্জ"}
FLT_SET = {"with": {"with"}, "against": {"against"}, "range": {"range"}, "with_range": {"with", "range"}, "against_range": {"against", "range"}}
REL_LB = {"with": "পক্ষে", "against": "বিপক্ষে", "range": "রেঞ্জ"}
ARROW = {1: "↑", -1: "↓", 0: "↔"}
MAX_IMG = 20                    # at most this many loss charts per press (albums of 10: Telegram flood control)
IMG_BEFORE = 45                 # trend candles drawn before the entry
FONT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts", "FreeSans.ttf")

D = {}                          # injected by register(): send, allowed, deny, lock, bot
S = dict(last=None, showing=False, mtg=1, ttf=0, n=2, flt="with", brk="range", armed=False, armed_at=0.0, last_date=None, buf=[], gen=0, task=None, prompt=None)
_LOCK = []                      # one asyncio.Lock: two batches are never processed at the same time
_CACHE = {}                     # (pair, lo, hi) -> (stored_at, t0, open[], close[]) minute arrays


# ---------------------------------------------------------------- parsing
LINE_RE = re.compile(r"^\s*M(\d{1,2})\s+([A-Za-z0-9/_]+(?:\s*-\s*OTC)?)\s+(\d{1,2}):(\d{2})(?!\d)\s*(BUY|PUT|UP|DOWN|CALL|SELL)?\s*(✅\s*[¹²³]?|❌)?", re.I)
DATE_YMD = re.compile(r"(?<!\d)(\d{4})\s*[-./]\s*(\d{1,2})\s*[-./]\s*(\d{1,2})(?!\d)")
DATE_DMY = re.compile(r"(?<!\d)(\d{1,2})\s*[-./]\s*(\d{1,2})\s*[-./]\s*(\d{4})(?!\d)")
BN = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def find_date(text):
    cands = []
    for m in DATE_YMD.finditer(text):
        cands.append((m.start(), (int(m.group(1)), int(m.group(2)), int(m.group(3)))))
    for m in DATE_DMY.finditer(text):
        cands.append((m.start(), (int(m.group(3)), int(m.group(2)), int(m.group(1)))))
    for _p, (y, mo, d) in sorted(cands):
        try:
            return dt.date(y, mo, d)
        except ValueError:
            continue
    return None


def parse_days(text, carry=None):
    """-> dict(segs=[[date|None, [items]], ...], skipped_pair, skipped_side). A line with a date switches the current date;
    rows before any date in this text use `carry` (the date of the previous message, e.g. '(2/2)' continuations)."""
    text = (text or "").replace("\ufe0f", "").translate(BN)
    cur, segs, seen, sk_pair, sk_side = carry, [], set(), 0, 0
    for ln in text.splitlines():
        m = LINE_RE.match(ln)
        if not m:
            d = find_date(ln)
            if d:
                cur = d
            continue
        tf, name, hh, mi, side, icon = int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4)), (m.group(5) or "").upper(), (m.group(6) or "")
        if not (1 <= tf <= 30 and 60 % tf == 0 and 0 <= hh < 24 and 0 <= mi < 60):
            continue
        pair = pairs.norm(name)
        if not pair:
            sk_pair += 1
            continue
        side = {"UP": "BUY", "CALL": "BUY", "DOWN": "PUT", "SELL": "PUT"}.get(side, side)
        if side not in ("BUY", "PUT"):
            sk_side += 1
            continue
        ic = None                                           # the icon pasted with the row (only shown as a cross-check)
        if icon.startswith("✅"):
            ic = ("W", SUP_REV.get(icon[-1], 0))
        elif icon.startswith("❌"):
            ic = ("L", None)
        key = (tf, pair, hh * 60 + mi, side)
        if (cur, key) in seen:
            continue
        seen.add((cur, key))
        if not segs or segs[-1][0] != cur:
            segs.append([cur, []])
        segs[-1][1].append(dict(tf=tf, pair=pair, E=hh * 60 + mi, side=side, key=key, icon=ic))
    return dict(segs=segs, skipped_pair=sk_pair, skipped_side=sk_side)


# ---------------------------------------------------------------- candles (read-only, from Neon through source.load_oc)
def day_ts(d):
    """unix seconds of 00:00 BDT (UTC+6) of the date: list times are BDT."""
    return int(dt.datetime(d.year, d.month, d.day, tzinfo=pairs.BDT).timestamp())


def _load_pair(pair, lo, hi):
    """-> (t0, open[], close[]) minute arrays (index = minute since t0, NaN = no candle) for [lo, hi)."""
    k = (pair, lo, hi)
    e = _CACHE.get(k)
    if e and time.time() - e[0] < CACHE_TTL:
        return e[1:]
    ts, o, c = source.load_oc(pair, lo, hi)
    t0 = lo // 3600 * 3600
    n = (hi - t0) // 60 + 1
    O, C = np.full(n, np.nan), np.full(n, np.nan)
    if len(ts):
        i = ((np.asarray(ts, dtype=np.int64) - t0) // 60).astype(np.int64)
        m = (i >= 0) & (i < n)
        O[i[m]] = np.asarray(o, dtype=float)[m]
        C[i[m]] = np.asarray(c, dtype=float)[m]
    _CACHE[k] = (time.time(), t0, O, C)
    while len(_CACHE) > CACHE_MAX:
        _CACHE.pop(next(iter(_CACHE)))
    return t0, O, C


# ---------------------------------------------------------------- trend
def tf_candles(t0, O, C, T):
    """M1 minute arrays -> T-minute candles (T divides 60, t0 is hour aligned) -> (start_ts[], open[], close[]) of the candles that exist."""
    m = (len(O) // T) * T
    o = O[:m].reshape(-1, T)[:, 0]
    c = C[:m].reshape(-1, T)[:, -1]
    ok = ~np.isnan(o) & ~np.isnan(c)
    st = t0 + np.arange(m // T, dtype=np.int64) * T * 60
    return st[ok], o[ok], c[ok]


def trend_states(o, c, n, flip=False, levels=False):
    """State after every candle: +1 UP, -1 DOWN, 0 RANGE (see the module doc). Body based, swings are known n candles late."""
    N = len(o)
    st = np.zeros(N, np.int8)
    shv, slv = np.full(N, np.nan), np.full(N, np.nan)       # the swing high / low known after every candle (for the loss charts)
    if N < 2 * n + 2:
        return (st, shv, slv) if levels else st
    top, bot = np.maximum(o, c), np.minimum(o, c)
    w = 2 * n + 1
    Wt, Wb = sliding_window_view(top, w), sliding_window_view(bot, w)
    ph = np.zeros(N, bool)
    pl = np.zeros(N, bool)
    ph[n:N - n] = (Wt[:, n] > Wt[:, :n].max(1)) & (Wt[:, n] >= Wt[:, n + 1:].max(1))
    pl[n:N - n] = (Wb[:, n] < Wb[:, :n].min(1)) & (Wb[:, n] <= Wb[:, n + 1:].min(1))
    SH = SL = None
    shc = slc = False                                   # a swing level is used up by the first close that breaks it
    state = 0
    for j in range(N):
        i = j - n
        if i >= n:
            if ph[i]:
                SH, shc = top[i], False
            if pl[i]:
                SL, slc = bot[i], False
        cj = c[j]
        if SH is not None and not shc and cj > SH:      # higher high
            state = (1 if flip else 0) if state == -1 else 1
            shc = True
        if SL is not None and not slc and cj < SL:      # lower low
            state = (-1 if flip else 0) if state == 1 else -1
            slc = True
        st[j] = state
        if SH is not None:
            shv[j] = SH
        if SL is not None:
            slv[j] = SL
    return (st, shv, slv) if levels else st


def relation(side, state):
    if state == 0:
        return "range"
    return "with" if (state == 1) == (side == "BUY") else "against"


# ---------------------------------------------------------------- result of ONE signal (from the candles)
def evaluate(it, d, arr, mtg):
    """-> ('win', level) | ('loss', None) | ('miss', None). Entry = the listed minute; MTG steps = the next candles; doji = win."""
    if arr is None:
        return "miss", None
    t0, O, C = arr
    want = 1 if it["side"] == "BUY" else -1
    i = (day_ts(d) + it["E"] * 60 - t0) // 60
    tf = it["tf"]
    for k in range(mtg + 1):
        a = i + k * tf
        b = a + tf - 1
        if a < 0 or b >= len(O) or np.isnan(O[a:b + 1]).any() or np.isnan(C[a:b + 1]).any():
            return "miss", None
        dd = np.sign(C[b] - O[a])
        if dd == want or dd == 0:
            return "win", k
    return "loss", None


def compute(per, st):
    """per = {date: {key: item}} -> {date: [(item, kind, level, rel, state)]} (blocking: database + numpy, run in a thread)."""
    need = {}                                           # pair -> [dmin, dmax, biggest trend tf]
    for d, its in per.items():
        for it in its.values():
            ttf = st["ttf"] or it["tf"]
            e = need.setdefault(it["pair"], [d, d, ttf])
            e[0], e[1], e[2] = min(e[0], d), max(e[1], d), max(e[2], ttf)
    data, errs = {}, []

    def one(pair):
        dmin, dmax, ttf = need[pair]
        look = min(max(360, LOOK_CANDLES * ttf), 5760)
        return pair, _load_pair(pair, day_ts(dmin) - look * 60, day_ts(dmax) + (24 * 60 + 180) * 60)

    with ThreadPoolExecutor(max_workers=max(1, min(3, len(need)))) as ex:
        futs = [ex.submit(one, p) for p in need]
        for f in futs:
            try:
                p, arr = f.result()
                data[p] = arr
            except Exception as e:  # noqa
                log.exception("trendfilter load failed")
                errs.append(str(e)[:120])
    series = {}                                         # (pair, ttf) -> (end_ts[], states[])
    out = {}
    for d in sorted(per):
        rows = []
        for it in per[d].values():
            arr = data.get(it["pair"])
            kind, lvl = evaluate(it, d, arr, st["mtg"])
            ttf = st["ttf"] or it["tf"]
            state = 0
            if arr is not None:
                k = (it["pair"], ttf)
                if k not in series:
                    cs, co, cc = tf_candles(arr[0], arr[1], arr[2], ttf)
                    sa, sh, sl = trend_states(co, cc, st["n"], st["brk"] == "flip", levels=True)
                    series[k] = (cs + ttf * 60, sa, cs, co, cc, sh, sl)
                ends, states = series[k][0], series[k][1]
                j = int(np.searchsorted(ends, day_ts(d) + it["E"] * 60, side="right")) - 1
                state = int(states[j]) if j >= 0 else 0
            rows.append((it, kind, lvl, relation(it["side"], state), state))
        out[d] = rows
    return out, errs, series


# ---------------------------------------------------------------- light loss charts (Pillow, small palette PNG ~20 KB)
def draw_loss(it, d, kind, lvl, rel, state, series, st):
    """One losing signal -> PNG bytes (or None): the trend candles before the entry, the traded candles shaded, BUY/PUT arrow,
    last swing high/low. Candles are drawn as bodies (the database has no wicks)."""
    from PIL import Image, ImageDraw, ImageFont
    ttf = st["ttf"] or it["tf"]
    sr = series.get((it["pair"], ttf))
    if not sr:
        return None
    ends, _states, cs, co, cc, shv, slv = sr
    e_ts = day_ts(d) + it["E"] * 60
    j = int(np.searchsorted(ends, e_ts, side="right")) - 1
    if j < 3:
        return None
    span = (st["mtg"] + 1) * it["tf"] * 60
    k1 = j + 1
    while k1 < len(cs) and cs[k1] < e_ts + span:
        k1 += 1
    a = max(0, j - IMG_BEFORE + 1)
    o, c, t = co[a:k1], cc[a:k1], cs[a:k1]
    n = len(o)
    top, bot = np.maximum(o, c), np.minimum(o, c)
    levels = [(float(shv[j]), "swing high", (200, 110, 0)), (float(slv[j]), "swing low", (30, 90, 200))]
    lo, hi = float(bot.min()), float(top.max())
    pad = (hi - lo) * 0.5 or abs(hi) * 0.001 or 1.0
    levels = [(v, nm, col) for v, nm, col in levels if v == v and lo - pad <= v <= hi + pad]
    for v, _nm, _c in levels:
        lo, hi = min(lo, v), max(hi, v)
    pad = (hi - lo) * 0.08 or 1.0
    lo, hi = lo - pad, hi + pad
    W, H, L, R, T, B = 720, 400, 12, 64, 58, 28
    img = Image.new("RGB", (W, H), (255, 255, 255))
    g = ImageDraw.Draw(img)
    try:
        f1, f2 = ImageFont.truetype(FONT, 17), ImageFont.truetype(FONT, 12)
    except Exception:  # noqa
        f1 = f2 = ImageFont.load_default()
    y = lambda v: T + (hi - v) / (hi - lo) * (H - T - B)  # noqa: E731
    cw = (W - L - R) / n
    for i in range(n):                                  # traded candles: light yellow column
        if a + i > j:
            g.rectangle([L + i * cw, T, L + (i + 1) * cw, H - B], fill=(255, 244, 204))
    for v, nm, col in levels:
        yy = y(v)
        for x in range(L, W - R, 10):
            g.line([x, yy, x + 5, yy], fill=col, width=1)
        g.text((W - R + 4, yy - 7), nm, fill=col, font=f2)
    for i in range(n):
        x0, x1 = L + i * cw + cw * 0.15, L + (i + 1) * cw - cw * 0.15
        col = (30, 160, 90) if c[i] > o[i] else (210, 60, 60) if c[i] < o[i] else (120, 120, 120)
        yt, yb = y(top[i]), y(bot[i])
        g.rectangle([x0, yt, x1, max(yb, yt + 1.5)], fill=col)
    xe = L + (j + 1 - a) * cw + cw / 2                  # the entry candle
    buy = it["side"] == "BUY"
    ye = y(top[j + 1 - a]) - 8 if not buy else y(bot[j + 1 - a]) + 8
    if j + 1 - a < n:
        g.polygon([(xe, ye + 14), (xe - 7, ye + 26), (xe + 7, ye + 26)] if buy else [(xe, ye - 6), (xe - 7, ye - 18), (xe + 7, ye - 18)],
                  fill=(30, 160, 90) if buy else (210, 60, 60))
    for i in range(0, n, max(1, n // 7)):               # time labels (BDT)
        tt = dt.datetime.fromtimestamp(int(t[i]), pairs.BDT)
        g.text((L + i * cw, H - B + 6), tt.strftime("%H:%M"), fill=(90, 90, 90), font=f2)
    res = "LOSS" if kind == "loss" else "WIN"
    g.text((L, 6), "%s  M%d  %02d:%02d  %s  %s" % (pairs.pretty(it["pair"]), it["tf"], it["E"] // 60, it["E"] % 60, it["side"], res), fill=(20, 20, 20), font=f1)
    g.text((L, 30), "%s  trend %s (%s)  candles M%d  swing %d" % (d.strftime("%Y-%m-%d"), {1: "UP", -1: "DOWN", 0: "RANGE"}[state],
                                                                 {"with": "with", "against": "against", "range": "range"}[rel], ttf, st["n"]),
           fill=(90, 90, 90), font=f2)
    g.text((W - R - 6 - 150, 8), "shaded = traded (MTG%d)" % st["mtg"], fill=(150, 120, 20), font=f2)
    img = img.convert("P", palette=Image.ADAPTIVE, colors=16)
    buf = io.BytesIO()
    img.save(buf, "PNG", optimize=True)
    return buf.getvalue()


def make_images(last):
    """The losing signals of the CHOSEN filter -> [(png bytes, caption)] (blocking: run in a thread). Max MAX_IMG, in time order."""
    st, flt = last["st"], last["flt"]
    losers = [(d, r) for d in sorted(last["res"]) for r in last["res"][d] if r[1] == "loss" and r[3] in FLT_SET[flt]]
    losers.sort(key=lambda x: (x[0], x[1][0]["E"], x[1][0]["pair"]))
    out = []
    for d, (it, kind, lvl, rel, state) in losers[:MAX_IMG]:
        try:
            png = draw_loss(it, d, kind, lvl, rel, state, last["series"], st)
        except Exception:  # noqa
            log.exception("trendfilter chart failed")
            png = None
        if png:
            out.append((png, "📅 %s • M%d %s %02d:%02d %s ❌ • %s %s" % (d.strftime("%m.%d"), it["tf"], pairs.pretty(it["pair"]), it["E"] // 60, it["E"] % 60,
                                                                    it["side"], ARROW[state], REL_LB[rel])))
    return out, len(losers)


# ---------------------------------------------------------------- numbers + messages
def counts(rows):
    """rows of (item, kind, lvl, rel, state) -> dict(win, loss, miss, w=[per level])."""
    n = dict(win=0, loss=0, miss=0, w=[0, 0, 0, 0])
    for _it, k, v, _r, _s in rows:
        n[k] += 1
        if k == "win" and v is not None and 0 <= v < 4:
            n["w"][v] += 1
    return n


def rate(w, l):
    return "%.1f%%" % (100.0 * w / (w + l)) if w + l else "-"


def mark(kind, v):
    if kind == "win":
        return "✅" + SUP.get(v, "")
    return "❌" if kind == "loss" else "❔"


def day_messages(d, rows, flt):
    """ONE day -> HTML messages: the signals of the chosen filter + the day's numbers (before -> after)."""
    keep = [r for r in rows if r[3] in FLT_SET[flt]]
    keep.sort(key=lambda r: (r[0]["E"], r[0]["pair"]))
    width = max([len(pairs.pretty(r[0]["pair"])) for r in keep] or [1])
    lines = ["M%d %s %02d:%02d %s %s %s %s" % (it["tf"], pairs.pretty(it["pair"]).ljust(width), it["E"] // 60, it["E"] % 60, it["side"],
                                              mark(k, v), ARROW[s], REL_LB[rel]) for it, k, v, rel, s in keep] or ["(এই ফিল্টারে কোনো সিগন্যাল নেই)"]
    head = "📅 - %s\n▬▬▬▬▬▬▬▬▬ • ▬▬▬▬▬▬▬▬▬\n" % d.strftime("%Y.%m.%d")
    parts, cur, size = [], [], 0
    for r in lines:
        if cur and size + len(r) + 1 > 3300:
            parts.append(cur)
            cur, size = [], 0
        cur.append(r)
        size += len(r) + 1
    if cur:
        parts.append(cur)
    a, b = counts(rows), counts(keep)
    foot = ["▬▬▬▬▬▬▬▬▬ • ▬▬▬▬▬▬▬▬▬",
            "🔹 আগে : %d সিগন্যাল • ✅ %d • ❌ %d • %s" % (a["win"] + a["loss"], a["win"], a["loss"], rate(a["win"], a["loss"])),
            "🔸 পরে (%s): %d সিগন্যাল • ✅ %d • ❌ %d • %s" % (FLT_LB[flt].split(" ", 1)[1], b["win"] + b["loss"], b["win"], b["loss"], rate(b["win"], b["loss"]))]
    if a["miss"]:
        foot.append("❔ ক্যান্ডেল ডেটা নেই: %d (হিসাবে ধরা হয়নি)" % a["miss"])
    out = []
    for i, part in enumerate(parts):
        h = head if len(parts) == 1 else head + "(%d/%d)\n" % (i + 1, len(parts))
        body = h + "<pre>%s</pre>" % html.escape("\n".join(part), quote=False)
        if i == len(parts) - 1:
            body += "\n" + html.escape("\n".join(foot), quote=False)
        out.append(body)
    return out


def _table(rows_, heads=("", "Total", "W", "L", "Rate")):
    wd = [max(len(str(r[i])) for r in rows_ + [list(heads)]) for i in range(len(heads))]
    fmt = lambda r: " ".join(str(v).ljust(wd[i]) if i == 0 else str(v).rjust(wd[i]) for i, v in enumerate(r))  # noqa: E731
    head = fmt(heads)
    return "\n".join([head, "-" * len(head)] + [fmt(r) for r in rows_])


def build_final(all_rows, ndays, pasted, flt):
    """The last small message: BEFORE / AFTER table + with / against / range split."""
    keep = [r for r in all_rows if r[3] in FLT_SET[flt]]
    a, b = counts(all_rows), counts(keep)
    ba = [["Before (সব)", a["win"] + a["loss"], a["win"], a["loss"], rate(a["win"], a["loss"])],
          ["After", b["win"] + b["loss"], b["win"], b["loss"], rate(b["win"], b["loss"])]]
    split = []
    for rel in ("with", "against", "range"):
        c = counts([r for r in all_rows if r[3] == rel])
        split.append([REL_LB[rel], c["win"] + c["loss"], c["win"], c["loss"], rate(c["win"], c["loss"])])
    txt = ["📊 <b>বিফোর / আফটার</b> (%d দিন)" % ndays, "<pre>%s</pre>" % html.escape(_table(ba), quote=False),
           "🧭 <b>ট্রেন্ড অনুযায়ী ভাগ</b>", "<pre>%s</pre>" % html.escape(_table(split), quote=False)]
    if a["miss"]:
        txt.append("❔ ক্যান্ডেল ডেটা নেই: %d" % a["miss"])
    if pasted and (pasted[0] + pasted[1]):
        txt.append("📋 পেস্ট করা লিস্টের নিজের আইকন: ✅ %d • ❌ %d • %s" % (pasted[0], pasted[1], rate(pasted[0], pasted[1])))
    txt.append("⚙️ ফিল্টার: %s • %s • ট্রেন্ড ক্যান্ডেল: %s • সুইং: %d • ট্রেন্ড ভাঙলে: %s" % (
        FLT_LB[flt], MTG_LB[S["mtg"]], TTF_LB[S["ttf"]], S["n"], BRK_LB[S["brk"]]))
    return "\n".join(txt)


# ---------------------------------------------------------------- Telegram glue
def _tick(on, label):
    return ("✅ " if on else "") + label


def text_main():
    on = S["armed"] and time.time() - S["armed_at"] < ARM_SECS
    return ("🧭 <b>ট্রেন্ড ফিল্টার</b>\n"
            "🟩🟩🟩🟩🟩🟩🟩🟩🟩\n"
            "📥 <b>কীভাবে ব্যবহার করবে</b>\n"
            "<blockquote>১. /engine15 (বা 14)-এর দিনের লিস্ট (📅 তারিখসহ) এখানে ফরওয়ার্ড/পেস্ট করো — একসাথে অনেক মেসেজ বা অনেক দিন দেওয়া যায়।\n"
            "২. পাঠানো শেষ হলে বট জিজ্ঞেস করবে — <b>✅ চাপলে</b> হিসাব হবে।\n"
            "৩. বট শুধু তারিখ, পেয়ার, টাইমফ্রেম, সময় ও ডিরেকশন নেয়; রেজাল্ট ক্যান্ডেল থেকে নিজে বের করে (ডজি = উইন)।</blockquote>\n"
            "🟦🟦🟦🟦🟦🟦🟦🟦🟦\n"
            "📖 <b>ট্রেন্ড কীভাবে ধরা হয়</b>\n"
            "<blockquote>📈 আপ: আগের সুইং হাই বডি-ক্লোজে ভেঙে নতুন হায়ার হাই → হায়ার লো (সুইং লো) বডি-ক্লোজে ভাঙা পর্যন্ত আপ\n"
            "📉 ডাউন: সুইং লো ভেঙে লোয়ার লো → লোয়ার হাই (সুইং হাই) বডি-ক্লোজে ভাঙা পর্যন্ত ডাউন\n"
            "↔️ ট্রেন্ড ভাঙলে রেঞ্জ, পরের হায়ার হাই/লোয়ার লোতে আবার ট্রেন্ড\n"
            "সিগন্যালের আগে যে ক্যান্ডেলগুলো বন্ধ হয়ে গেছে শুধু সেগুলো দেখা হয়।</blockquote>\n"
            "🟧🟧🟧🟧🟧🟧🟧🟧🟧\n"
            "⚙️ <b>বর্তমান সেটিং</b>\n"
            "🎯 ফিল্টার: <b>%s</b>\n🔁 MTG: <b>%s</b>\n🕯 ট্রেন্ড ক্যান্ডেল: <b>%s</b> • সুইং: <b>%d</b>\n🔀 ট্রেন্ড ভাঙলে: <b>%s</b>\n"
            "🟩🟩🟩🟩🟩🟩🟩🟩🟩\n%s") % (
        FLT_LB[S["flt"]], MTG_LB[S["mtg"]], TTF_LB[S["ttf"]], S["n"], BRK_LB[S["brk"]],
        "🟢 <b>লিস্টের অপেক্ষায় আছি</b>" if on else "⚪ <b>বন্ধ</b> — /trendfilter চাপলে চালু হবে")


def kb_main():
    f = list(FLT_LB.items())
    return Markup([
        [Btn(_tick(S["flt"] == k, lb), callback_data="tf:flt:%s" % k) for k, lb in f[:3]],      # পক্ষে | বিপক্ষে | শুধু রেঞ্জ
        [Btn(_tick(S["flt"] == k, lb), callback_data="tf:flt:%s" % k) for k, lb in f[3:]],     # পক্ষে+রেঞ্জ | বিপক্ষে+রেঞ্জ
        [Btn(_tick(S["mtg"] == v, lb), callback_data="tf:mtg:%d" % v) for v, lb in MTG_LB.items()],
        [Btn(_tick(S["ttf"] == v, lb), callback_data="tf:ttf:%d" % v) for v, lb in TTF_LB.items()],
        [Btn(_tick(S["n"] == v, "সুইং %d" % v), callback_data="tf:n:%d" % v) for v in N_LB],
        [Btn(_tick(S["brk"] == k, lb), callback_data="tf:brk:%s" % k) for k, lb in BRK_LB.items()],
        [Btn("🧹 জমা মুছো", callback_data="tf:clr:0"), Btn("⏹ বন্ধ", callback_data="tf:off:0")]])


async def cmd_trendfilter(update, ctx):
    if not D["allowed"](update):
        return await D["deny"](update)
    S["armed"], S["armed_at"] = True, time.time()
    await update.effective_message.reply_text(text_main(), reply_markup=kb_main(), parse_mode="HTML")


async def on_cb(update, ctx):
    q = update.callback_query
    if not D["allowed"](update):
        return await q.answer("অনুমতি নেই", show_alert=True)
    _p, key, val = q.data.split(":")
    await q.answer()
    if key == "flt" and val in FLT_LB:
        S["flt"] = val
    elif key == "mtg":
        S["mtg"] = int(val)
    elif key == "ttf":
        S["ttf"] = int(val)
    elif key == "n":
        S["n"] = int(val)
    elif key == "brk" and val in BRK_LB:
        S["brk"] = val
    elif key == "go":
        if not S["buf"]:
            try:
                await q.edit_message_text("ℹ️ হিসাব করার মতো জমা করা লিস্ট নেই। লিস্ট ফরওয়ার্ড করো।")
            except BadRequest:
                pass
            return
        S["prompt"] = None
        try:
            await q.message.delete()
        except Exception:  # noqa
            pass
        S["task"] = asyncio.create_task(_run_go(q.message.chat_id))
        return
    elif key == "show":
        if not S["last"]:
            await q.message.reply_text("ℹ️ আগের হিসাবটা আর নেই। লিস্ট আবার দিয়ে হিসাব করো।")
        elif S["showing"]:
            await q.message.reply_text("⏳ ছবি বানানো চলছে, একটু অপেক্ষা করো।")
        else:
            S["showing"] = True
            asyncio.create_task(_run_show(q.message.chat_id))
        return
    elif key == "cancel":
        S["buf"].clear()
        S["gen"] += 1
        S["prompt"] = None
        try:
            await q.edit_message_text("🗑 জমা করা লিস্ট মুছে ফেলা হলো।")
        except BadRequest:
            pass
        return
    elif key == "clr":
        S["buf"].clear()
        S["last"] = None
        S["gen"] += 1
        S["last_date"] = None
        await _drop_prompt()
    elif key == "off":
        S["armed"] = False
        S["buf"].clear()
        S["gen"] += 1
        await _drop_prompt()
    try:
        await q.edit_message_text(text_main(), reply_markup=kb_main(), parse_mode="HTML")
    except BadRequest:
        pass


async def on_text(update, ctx):
    """Own group (-22). Reads a forwarded/pasted day list while armed. Everything else passes through."""
    msg = update.effective_message
    if not msg or not msg.text:
        return
    now = time.time()
    if not S["armed"] or now - S["armed_at"] > ARM_SECS or not D["allowed"](update):
        return
    pd = parse_days(msg.text, S["last_date"])
    if not any(items for _d, items in pd["segs"]):
        d = find_date(msg.text.translate(BN))
        if d and len(msg.text) < 60:                    # just a date typed/forwarded: remember it for the next lists
            S["last_date"] = d
            await msg.reply_text("📅 তারিখ %s ধরা হলো। এবার লিস্ট ফরওয়ার্ড করো।" % d.strftime("%Y.%m.%d"))
            raise ApplicationHandlerStop
        return
    S["armed_at"] = now
    if any(d is None for d, _items in pd["segs"]):
        await msg.reply_text("📅 এই মেসেজে তারিখ পাইনি। আগে তারিখসহ মেসেজ ফরওয়ার্ড করো, অথবা শুধু তারিখ লেখো (যেমন 2026-11-13), তারপর লিস্ট দাও।")
        raise ApplicationHandlerStop
    S["last_date"] = pd["segs"][-1][0]
    S["buf"].append(pd)
    S["gen"] += 1
    S["task"] = asyncio.create_task(_show_prompt(S["gen"], update.effective_chat.id))
    raise ApplicationHandlerStop


def _pending():
    per = {}
    for b in S["buf"]:
        for d, items in b["segs"]:
            per.setdefault(d, set()).update(it["key"] for it in items)
    return len(S["buf"]), sorted(per), sum(len(v) for v in per.values())


async def _drop_prompt():
    pr, S["prompt"] = S["prompt"], None
    if pr:
        try:
            await D["bot"]().delete_message(*pr)
        except Exception:  # noqa
            pass


async def _show_prompt(gen, chat_id):
    """After the last forwarded message of a burst: ONE 'finished?' message with the buttons."""
    try:
        await asyncio.sleep(PROMPT_SECS)
        if gen != S["gen"] or not S["buf"]:
            return
        n, dates, total = _pending()
        await _drop_prompt()
        ds = ", ".join(d.strftime("%m.%d") for d in dates[:8]) + (" …" if len(dates) > 8 else "")
        text = ("📥 জমা হয়েছে: %d টা মেসেজ • %d দিন (%s) • %d টা সিগন্যাল\n\n"
                "লিস্ট পাঠানো শেষ হয়েছে? শেষ হলে নিচের বাটন চাপো। না চাপলে ধরে নেব আরও পাঠাবে — জমা থাকবে।") % (n, len(dates), ds, total)
        kb = Markup([[Btn("✅ হ্যাঁ, শেষ — হিসাব করো", callback_data="tf:go:0")], [Btn("🗑 জমা মুছে ফেলো", callback_data="tf:cancel:0")]])
        m = await D["send"](chat_id, text, reply_markup=kb)
        if m is not None and gen == S["gen"]:
            S["prompt"] = (chat_id, m.message_id)
        elif m is not None:
            try:
                await D["bot"]().delete_message(chat_id, m.message_id)
            except Exception:  # noqa
                pass
    except Exception:  # noqa
        log.exception("trendfilter prompt failed")


async def _run_go(chat_id):
    try:
        if not _LOCK:
            _LOCK.append(asyncio.Lock())
        async with _LOCK[0]:
            await _process(chat_id)
    except Exception as e:  # noqa
        log.exception("trendfilter go failed")
        await D["send"](chat_id, "❌ ট্রেন্ড ফিল্টার হয়নি: %s" % e)


async def _process(chat_id):
    buf, S["buf"] = S["buf"], []
    if not buf:
        return
    per = {}                                            # date -> {key: item}  (same day in several messages = one list)
    for b in buf:
        for d, items in b["segs"]:
            day_items = per.setdefault(d, {})
            for it in items:
                day_items.setdefault(it["key"], it)
    dates = sorted(per)
    total = sum(len(v) for v in per.values())
    sk_pair = sum(b["skipped_pair"] for b in buf)
    sk_side = sum(b["skipped_side"] for b in buf)
    st = dict(mtg=S["mtg"], ttf=S["ttf"], n=S["n"], brk=S["brk"])
    flt = S["flt"]
    prog = await D["send"](chat_id, "⏳ %d টা মেসেজ • %d দিন • %d টা সিগন্যালের ক্যান্ডেল পড়ে ট্রেন্ড বের করছি…" % (len(buf), len(dates), total))
    try:
        res, errs, series = await asyncio.to_thread(compute, per, st)
        S["last"] = dict(res=res, series=series, st=st, flt=flt)
        all_rows = []
        pw = pl = 0
        for d in dates:
            rows = res[d]
            all_rows += rows
            for it, _k, _v, _r, _s in rows:
                if it.get("icon"):
                    if it["icon"][0] == "W":
                        pw += 1
                    else:
                        pl += 1
            for t in day_messages(d, rows, flt):
                await D["send"](chat_id, t, parse_mode="HTML")
        has_loss = any(r[1] == "loss" and r[3] in FLT_SET[flt] for r in all_rows)
        kb = Markup([[Btn("🖼 লস ক্যান্ডেল দেখাও", callback_data="tf:show:0")]]) if has_loss else None
        await D["send"](chat_id, build_final(all_rows, len(dates), (pw, pl), flt), parse_mode="HTML", reply_markup=kb)
        notes = []
        if sk_pair:
            notes.append("%d টা লাইনের পেয়ার চিনিনি" % sk_pair)
        if sk_side:
            notes.append("%d টা লাইনে BUY/PUT নেই" % sk_side)
        if errs:
            notes.append("ডাটাবেজ সমস্যা: %s" % errs[0])
        if notes:
            await D["send"](chat_id, "ℹ️ " + " • ".join(notes))
    except Exception as e:  # noqa
        log.exception("trendfilter failed")
        await D["send"](chat_id, "❌ ট্রেন্ড ফিল্টার হয়নি: %s" % e)
    finally:
        if prog:
            try:
                await prog.delete()
            except Exception:  # noqa
                pass


async def _run_show(chat_id):
    """Button 'লস ক্যান্ডেল দেখাও': light PNG charts of the losing signals of the last run, sent as albums of up to 10."""
    prog = None
    try:
        last = S["last"]
        prog = await D["send"](chat_id, "🖼 লস ক্যান্ডেলের হালকা ছবি বানাচ্ছি…")
        try:
            imgs, total = await asyncio.to_thread(make_images, last)
        except ImportError:
            await D["send"](chat_id, "❌ ছবি বানাতে Pillow লাগে। requirements.txt-এ Pillow আছে কি না দেখো এবং আবার ডিপ্লয় করো।")
            return
        if not imgs:
            await D["send"](chat_id, "ℹ️ ছবি বানানোর মতো লস সিগন্যাল পাইনি।")
            return
        from telegram import InputMediaPhoto
        for i in range(0, len(imgs), 10):
            chunk = imgs[i:i + 10]
            media = [InputMediaPhoto(png, caption=cap) for png, cap in chunk]
            if len(media) == 1:
                await D["bot"]().send_photo(chat_id, chunk[0][0], caption=chunk[0][1])
            else:
                await D["bot"]().send_media_group(chat_id, media)
            if i + 10 < len(imgs):
                await asyncio.sleep(2.0)
        if total > len(imgs):
            await D["send"](chat_id, "ℹ️ মোট %d টা লস; প্রথম %d টার ছবি দেওয়া হলো।" % (total, len(imgs)))
    except Exception as e:  # noqa
        log.exception("trendfilter show failed")
        await D["send"](chat_id, "❌ ছবি পাঠানো হয়নি: %s" % e)
    finally:
        S["showing"] = False
        if prog:
            try:
                await prog.delete()
            except Exception:  # noqa
                pass


async def _clear_wait(update, ctx):
    """Another engine's command / button was used: stop reading forwarded lists (does not stop the other handler)."""
    S["armed"] = False
    S["buf"].clear()
    S["gen"] += 1
    await _drop_prompt()


def register(app, send, allowed, deny, lock, bot_getter):
    """Called once from bot.py main(): own command (/trendfilter), callbacks (tf:) and text handler — nothing existing is changed."""
    D.update(send=send, allowed=allowed, deny=deny, lock=lock, bot=bot_getter)
    app.add_handler(CommandHandler("trendfilter", cmd_trendfilter))
    app.add_handler(CallbackQueryHandler(on_cb, pattern=r"^tf:"))
    app.add_handler(CommandHandler(["engine3", "engine4", "engine6", "engine8", "engine9", "engine10", "engine11", "engine12", "engine13", "engine14",
                                    "engine15", "engine16", "engine17", "otctest", "realtest", "bugotcchecker", "mtgshift"], _clear_wait), group=-23)
    app.add_handler(CallbackQueryHandler(_clear_wait, pattern=r"^(e3|e4|e6|e8|e9|e10|e11|e12|e13|e14|e15|e16|e17|ot|rt|bo|ms):"), group=-23)
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text), group=-22)


COMMAND = BotCommand("trendfilter", "ট্রেন্ড ফিল্টার: লিস্ট পেস্ট করলে ট্রেন্ডের পক্ষে/বিপক্ষে ছেঁকে বিফোর-আফটার উইন রেট")
