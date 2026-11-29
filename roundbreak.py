"""Round Number Breakout Report — /roundbreak (own file; every other engine stays untouched, nothing is imported from them).

Question it answers: when a candle BREAKS a round number, which of the next candles (#1, #2, #3 ... #N) goes the SAME way as the breakout candle?
  Round number = a price whose last 2 digits are 00 (e.g. 0.48100, 0.48200 on a 5-digit pair; 150.100 on a 3-digit pair); "000" = bigger rounds.
  GREEN break : the candle opens below the round number and closes at/above it.   RED break : opens above and closes at/below it.
  (the database holds open/close only, so a break = the candle BODY crosses the level, not a wick touch)
For every pair and every n the report counts, among the breakout candles: how many times candle #n was the same colour as the breakout candle / the opposite
colour / a doji, and compares the same-colour share with the BASELINE (how often a candle of that colour appears at all in the same pair and period) —
without a baseline "52% green" means nothing, because an ordinary candle is ~49% green. z = distance from the baseline in standard deviations.
Optional MTG columns: trading candle #n in the break direction with MTG1 / MTG2 (the next candle(s) win it if #n fails). Doji / missing candle = skipped.
Time = BDT (UTC+6). Real market 12:00-23:59, OTC 00:00-23:59 (by the candle after the break). Several pairs = one PDF (summary matrix + a page per pair).
"""
import asyncio
import csv
import datetime as dt
import io
import logging
import re
import time

import numpy as np
from telegram import BotCommand, InlineKeyboardButton as Btn, InlineKeyboardMarkup as Markup
from telegram.error import BadRequest
from telegram.ext import ApplicationHandlerStop, CallbackQueryHandler, CommandHandler, MessageHandler, filters

import pairs
import source

try:
    import style
except Exception:  # noqa
    style = None

log = logging.getLogger("roundbreak")
OFF = 6 * 3600
HOURS_REAL = list(range(12, 24))
HOURS_ALL = list(range(24))
MAX_DAYS = 365
WAIT_SECS = 900
PERIOD_DAYS = {1: 30, 2: 60, 3: 90, 6: 180, 12: 365}
PRESETS = (1, 2, 3, 6, 12)
OUT_LB = {"PDF": "📄 PDF", "CSV": "📊 CSV", "BOTH": "📄+📊 দুটোই"}
OUT_TX = {"PDF": "PDF", "CSV": "CSV", "BOTH": "PDF + CSV"}
N_PRESETS = (5, 8, 10, 15)
MIN_PRESETS = (10, 30, 50, 100)
D = {}
S = dict(mkt="real", tf=1, months=3, N=10, lv=2, mtg=[], out="PDF", minn=30, pairs=[], page="main", wait=False, wait_at=0.0)


# ====================================================================== period helpers
def period_days(months):
    return PERIOD_DAYS.get(months) or max(1, int(round(months * 30)))


def period_label(months):
    d = period_days(months)
    if d == 365:
        return "1Y"
    if d % 30 == 0 and d != 360:
        return "%dM" % (d // 30)
    return "%d দিন" % d


def period_label_en(months):
    d = period_days(months)
    if d == 365:
        return "1 year"
    if d % 30 == 0 and d != 360:
        m = d // 30
        return "1 month" if m == 1 else "%d months" % m
    return "%d days" % d


def parse_period(txt):
    t = txt.strip().lower().replace(" ", "")
    m = re.fullmatch(r"(\d+(?:\.\d+)?)(d|day|days|দিন|m|mo|month|months|মাস|y|yr|year|years|বছর)?", t)
    if not m:
        return None
    n, unit = float(m.group(1)), (m.group(2) or "m")
    days = n if unit.startswith(("d", "দ")) else (n * 365 if unit.startswith(("y", "ব")) else n * 30)
    days = int(round(days))
    if days < 1 or days > MAX_DAYS:
        return None
    if days == 365:
        return 12
    return days // 30 if days % 30 == 0 else days / 30.0


def _ts_str(local_sec):
    return dt.datetime.fromtimestamp(int(local_sec), dt.timezone.utc).strftime("%Y-%m-%d %H:%M")


# ====================================================================== candles
def build_tf(ts, o, c, tf):
    """M1 rows -> (local start seconds, open, close) of tf-minute candles. A tf>1 candle needs all its tf one-minute candles."""
    ts = np.asarray(ts, np.int64)
    o = np.asarray(o, np.float64)
    c = np.asarray(c, np.float64)
    good = ~(np.isnan(o) | np.isnan(c))
    ts, o, c = ts[good], o[good], c[good]
    if len(ts) == 0:
        return np.zeros(0, np.int64), np.zeros(0), np.zeros(0)
    loc = ts + OFF
    if tf == 1:
        return loc - loc % 60, o, c
    b = loc // (60 * tf)
    chg = np.flatnonzero(np.diff(b)) + 1
    first = np.concatenate(([0], chg))
    last = np.concatenate((chg - 1, [len(b) - 1]))
    ok = ((last - first + 1) == tf) & ((loc[last] - loc[first]) == (tf - 1) * 60)
    first, last = first[ok], last[ok]
    return b[first] * 60 * tf, o[first], c[last]


def infer_digits(x):
    """Number of decimals of the quote (0.48139 -> 5, 150.123 -> 3), taken from the data itself."""
    x = np.asarray(x, np.float64)
    x = x[np.isfinite(x)][-40000:]
    if len(x) == 0:
        return 5
    for d in range(0, 9):
        sc = 10.0 ** d
        if np.max(np.abs(x * sc - np.round(x * sc))) < 1e-4:
            return d
    return 8


# ====================================================================== statistics
def _outcome(dirv, n, k, DD, OK, sig_count):
    """Trade candle #n in the break direction with k MTG steps. 1 win, -1 loss, 2 skipped (doji / missing candle)."""
    res = np.zeros(sig_count, np.int8)
    for s in range(k + 1):
        ds, oks = DD[n + s], OK[n + s]
        act = res == 0
        res[act & ~oks] = 2
        act = res == 0
        win = act & (ds == dirv)
        res[win] = 1
        res[act & ~win & (ds == 0)] = 2
    res[res == 0] = -1
    return res


def _z(p, p0, dec):
    if dec <= 0 or p0 <= 0 or p0 >= 1:
        return 0.0
    return (p - p0) / np.sqrt(p0 * (1 - p0) / dec)


def analyze(pair, ts, o, c, tf, months, N, lv, mtgs):
    """-> dict (None when there is not enough data)."""
    o = np.asarray(o, np.float64)
    c = np.asarray(c, np.float64)
    digits = infer_digits(np.concatenate((o[-20000:], c[-20000:])))
    t, op, cl = build_tf(ts, o, c, tf)
    n_c = len(t)
    if n_c < 300:
        return None
    sc = 10.0 ** digits
    oi = np.round(op * sc).astype(np.int64)
    ci = np.round(cl * sc).astype(np.int64)
    Sx = 10 ** lv                                       # level step in price ticks: 100 -> last 2 digits 00
    d = np.sign(ci - oi).astype(np.int8)
    step = tf * 60
    days = period_days(months)
    last_day = int(t[-1] // 86400)
    start_t = (last_day - days + 1) * 86400
    hours = HOURS_ALL if pairs.is_otc(pair) else HOURS_REAL
    hm = (t >= start_t) & np.isin((t % 86400) // 3600, hours)
    gcnt, rcnt = int(((d > 0) & hm).sum()), int(((d < 0) & hm).sum())
    if gcnt + rcnt < 100:
        return None
    base = {1: gcnt / float(gcnt + rcnt), -1: rcnt / float(gcnt + rcnt)}
    inper = np.isin(((t + step) % 86400) // 3600, hours) & ((t + step) >= start_t)
    up = (d > 0) & ((ci // Sx) > (oi // Sx))
    dn = (d < 0) & ((-((-ci) // Sx)) < (-((-oi) // Sx)))
    mtgs = sorted(set(k for k in mtgs if k in (1, 2)))
    kmax = max(mtgs) if mtgs else 0
    M = N + kmax
    mid = start_t + (int(t[-1]) - start_t) // 2
    res = dict(pair=pair, tf=tf, months=months, N=N, lv=lv, digits=digits, level=Sx / sc, mtgs=mtgs, n_candles=int(n_c), base=base,
               first=_ts_str(start_t)[:10], last=_ts_str(t[-1])[:10], hours=hours, days=int(np.unique(t[hm] // 86400).size))
    for key, mask, dirv in (("g", up & inper, 1), ("r", dn & inper, -1)):
        sig = np.flatnonzero(mask)
        E = int(len(sig))
        DD, OK = {}, {}
        tt = t[sig]
        for m in range(1, M + 1):
            tg = tt + m * step
            pos = np.searchsorted(t, tg)
            pc = np.minimum(pos, n_c - 1)
            ok = (pos < n_c) & (t[pc] == tg)
            OK[m] = ok
            DD[m] = np.where(ok, d[pc], 0).astype(np.int8)
        half = tt > mid
        rows = []
        for n in range(1, N + 1):
            ok, dd = OK[n], DD[n]
            same, opp, doj = ok & (dd == dirv), ok & (dd == -dirv), ok & (dd == 0)
            s_, o_, j_ = int(same.sum()), int(opp.sum()), int(doj.sum())
            dec = s_ + o_
            p = s_ / dec if dec else 0.0
            h1s, h1d = int((same & ~half).sum()), int(((same | opp) & ~half).sum())
            h2s, h2d = int((same & half).sum()), int(((same | opp) & half).sum())
            rec = dict(n=n, valid=int(ok.sum()), same=s_, opp=o_, doji=j_, dec=dec, p=p, z=float(_z(p, base[dirv], dec)),
                       h1=(h1s, h1d), h2=(h2s, h2d), m={})
            for k in mtgs:
                r = _outcome(dirv, n, k, DD, OK, E)
                rec["m"][k] = (int((r == 1).sum()), int((r == -1).sum()))
            rows.append(rec)
        res[key] = dict(E=E, rows=rows)
    return res


def pct(x, n):
    return "%.1f%%" % (100.0 * x / n) if n else "-"


def all_cells(results, minn):
    """Every (pair, colour, n) cell that has enough breakouts, for ranking."""
    out = []
    for r in results:
        for key in ("g", "r"):
            if r[key]["E"] < minn:
                continue
            for rec in r[key]["rows"]:
                if rec["dec"] >= minn:
                    out.append((r, key, rec))
    return out


# ====================================================================== CSV
def make_csv(results):
    out = io.StringIO()
    w = csv.writer(out)
    head = ["pair", "break_colour", "timeframe", "level_step_price", "breakouts", "candle_no", "valid", "same_colour", "opposite", "doji", "same_pct_of_decided",
            "baseline_pct", "z", "first_half_same", "first_half_decided", "second_half_same", "second_half_decided"]
    mt = sorted(set(k for r in results for k in r["mtgs"]))
    for k in mt:
        head += ["MTG%d_win" % k, "MTG%d_loss" % k]
    w.writerow(head)
    for r in results:
        for key, lab in (("g", "GREEN"), ("r", "RED")):
            for rec in r[key]["rows"]:
                row = [r["pair"], lab, "M%d" % r["tf"], "%g" % r["level"], r[key]["E"], rec["n"], rec["valid"], rec["same"], rec["opp"], rec["doji"],
                       "%.2f" % (100 * rec["p"]) if rec["dec"] else "", "%.2f" % (100 * r["base"][1 if key == "g" else -1]), "%.2f" % rec["z"],
                       rec["h1"][0], rec["h1"][1], rec["h2"][0], rec["h2"][1]]
                for k in mt:
                    x = rec["m"].get(k)
                    row += [x[0], x[1]] if x else ["", ""]
                w.writerow(row)
    return out.getvalue().encode("utf-8-sig")


# ====================================================================== PDF (English text)
def make_pdf(results, st):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    NAVY, LINE, ZEBRA = colors.Color(0.12, 0.2, 0.36), colors.Color(0.7, 0.72, 0.76), colors.Color(0.96, 0.97, 0.98)
    GREEN, RED = colors.Color(0.1, 0.5, 0.2), colors.Color(0.72, 0.12, 0.12)
    Z3P, Z2P, Z2N, Z3N = colors.Color(0.55, 0.82, 0.55), colors.Color(0.82, 0.94, 0.82), colors.Color(0.98, 0.86, 0.86), colors.Color(0.95, 0.6, 0.6)
    h1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=14, leading=17, textColor=NAVY)
    h2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=10.5, leading=13, textColor=NAVY, spaceBefore=6, spaceAfter=3)
    p9 = ParagraphStyle("p9", fontName="Helvetica", fontSize=8.2, leading=10.6)
    page = landscape(A4)
    M = 20
    N, minn = st["N"], st["minn"]
    lvl = "last 2 digits 00" if st["lv"] == 2 else "last 3 digits 000"
    r0 = results[0]

    def zcol(z):
        return Z3P if z >= 3 else (Z2P if z >= 2 else (Z3N if z <= -3 else (Z2N if z <= -2 else None)))

    story = [Paragraph("Round Number Breakout Report  (M%d)" % r0["tf"], h1)]
    story.append(Paragraph(
        "Period: %s to %s (last %s)   |   Round number = price with %s   |   Pairs: %d   |   Entry hours: real 12:00-23:59, OTC 00:00-23:59 BDT (UTC+6)   |   "
        "Minimum breakouts per row: %d" % (r0["first"], r0["last"], period_label_en(r0["months"]), lvl, len(results), minn), p9))
    story.append(Paragraph(
        "<b>What this shows:</b> a <b>GREEN break</b> = a candle that opens below a round number and closes at or above it; a <b>RED break</b> = opens above and closes at or below it "
        "(database has open/close only, so it is the candle body that crosses the level). For every pair the table says how often candle <b>#n after the break candle</b> "
        "(#1 = the very next candle) has the <b>same colour</b> as the break candle. "
        "<b>Baseline</b> = how often a candle of that colour appears at all in that pair and period (about 50%%): only a number clearly above the baseline means something. "
        "<b>z</b> = distance from the baseline in standard deviations. Cell colour: dark green z >= 3, light green z >= 2, light red z <= -2, dark red z <= -3. "
        "<b>Careful:</b> with many pairs x %d candle numbers x 2 colours, about 1 cell in 20 reaches |z| >= 2 by pure luck, and nearby breakouts overlap, so treat a green cell as a "
        "<b>lead to verify</b> (check that both halves of the period agree - see the pair pages - and re-run on another period), not as proof." % N, p9))
    story.append(Spacer(1, 4))

    # ---- summary matrices
    for key, lab, tc in (("g", "GREEN breaks - % of candle #n after the break that is GREEN (same colour)", GREEN),
                         ("r", "RED breaks - % of candle #n after the break that is RED (same colour)", RED)):
        head = ["Pair", "Breaks"] + ["#%d" % n for n in range(1, N + 1)]
        rows = [head]
        st_ = [("BACKGROUND", (0, 0), (-1, 0), tc), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
               ("FONTSIZE", (0, 0), (-1, -1), 7.4), ("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
               ("GRID", (0, 0), (-1, -1), 0.4, LINE), ("TOPPADDING", (0, 0), (-1, -1), 1.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6)]
        for i, r in enumerate(results):
            row = [pairs.pretty(r["pair"]), r[key]["E"]]
            for rec in r[key]["rows"]:
                if r[key]["E"] < minn or rec["dec"] < minn:
                    row.append("-")
                else:
                    row.append("%.1f" % (100 * rec["p"]))
                    c = zcol(rec["z"])
                    if c is not None:
                        st_.append(("BACKGROUND", (2 + rec["n"] - 1, i + 1), (2 + rec["n"] - 1, i + 1), c))
            rows.append(row)
        base_txt = ", ".join("%s %.1f" % (pairs.pretty(r["pair"]), 100 * r["base"][1 if key == "g" else -1]) for r in results[:12])
        cw = [78, 44] + [38] * N
        sc = min(1.0, (page[0] - 2 * M) / float(sum(cw)))
        t = Table(rows, repeatRows=1, colWidths=[w_ * sc for w_ in cw])
        t.setStyle(TableStyle(st_))
        story.append(Paragraph(lab, h2))
        story.append(t)
        story.append(Paragraph("<i>Baselines (share of %s candles in that pair): %s%s</i>" % ("green" if key == "g" else "red", base_txt, " ..." if len(results) > 12 else ""), p9))

    # ---- one page per pair
    for r in results:
        story.append(PageBreak())
        story.append(Paragraph("%s - M%d   (round-number step %g, %d digits; %d trading days)" % (pairs.pretty(r["pair"]), r["tf"], r["level"], r["digits"], r["days"]), h1))
        for key, lab, tc in (("g", "GREEN break", GREEN), ("r", "RED break", RED)):
            E = r[key]["E"]
            b = r["base"][1 if key == "g" else -1]
            head = ["Candle #", "Valid", "Same colour", "Opposite", "Doji", "Baseline", "z", "1st half same%", "2nd half same%"]
            cw = [44, 44, 80, 80, 40, 50, 40, 70, 70]
            for k in r["mtgs"]:
                head.append("MTG%d win" % k)
                cw.append(90)
            rows = [head]
            stl = [("BACKGROUND", (0, 0), (-1, 0), tc), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                   ("FONTSIZE", (0, 0), (-1, -1), 7.6), ("ALIGN", (0, 0), (-1, -1), "CENTER"), ("GRID", (0, 0), (-1, -1), 0.4, LINE),
                   ("TOPPADDING", (0, 0), (-1, -1), 1.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6)]
            for i, rec in enumerate(r[key]["rows"]):
                row = ["#%d" % rec["n"], rec["valid"], "%d (%s)" % (rec["same"], pct(rec["same"], rec["dec"])), "%d (%s)" % (rec["opp"], pct(rec["opp"], rec["dec"])),
                       rec["doji"], "%.1f%%" % (100 * b), "%+.1f" % rec["z"], pct(*rec["h1"]), pct(*rec["h2"])]
                for k in r["mtgs"]:
                    w_, l_ = rec["m"][k]
                    row.append("%d/%d (%s)" % (w_, w_ + l_, pct(w_, w_ + l_)))
                rows.append(row)
                c = zcol(rec["z"])
                if c is not None and E >= minn:
                    stl.append(("BACKGROUND", (2, i + 1), (2, i + 1), c))
                    stl.append(("BACKGROUND", (6, i + 1), (6, i + 1), c))
            sc = min(1.0, (page[0] - 2 * M) / float(sum(cw)))
            t = Table(rows, repeatRows=1, colWidths=[w_ * sc for w_ in cw], hAlign="LEFT")
            t.setStyle(TableStyle(stl))
            story.append(Paragraph("%s - %d breakouts%s" % (lab, E, "" if E >= minn else "  (fewer than %d: too few to trust)" % minn), h2))
            story.append(t)
    bio = io.BytesIO()
    SimpleDocTemplate(bio, pagesize=page, leftMargin=M, rightMargin=M, topMargin=M, bottomMargin=M, title="Round number breakout report").build(story)
    bio.seek(0)
    return bio


# ====================================================================== Telegram summary (Bengali)
def summary_text(results, st):
    r0 = results[0]
    cells = all_cells(results, st["minn"])
    L = ["🎯 রাউন্ড নাম্বার ব্রেকআউট • %d মিনিট • %s (%s → %s) • %d পেয়ার" % (r0["tf"], period_label(r0["months"]), r0["first"], r0["last"], len(results)), ""]
    pos = sorted([c for c in cells if c[2]["z"] > 0], key=lambda c: -c[2]["z"])[:8]
    if pos:
        L.append("🏆 ব্রেকের পর সেম রঙে যাওয়ার সবচেয়ে বেশি ঝোঁক (বেসলাইনের চেয়ে বেশি):")
        for r, key, rec in pos:
            b = r["base"][1 if key == "g" else -1]
            L.append("%s %s • #%d ক্যান্ডেল সেম রঙ: %s (বেসলাইন %.1f%%, n=%d, z=%+.1f) • অর্ধ১ %s / অর্ধ২ %s" % (
                "🟢" if key == "g" else "🔴", pairs.pretty(r["pair"]), rec["n"], pct(rec["same"], rec["dec"]), 100 * b, rec["dec"], rec["z"], pct(*rec["h1"]), pct(*rec["h2"])))
    else:
        L.append("ন্যূনতম %d ব্রেকআউটের মতো কোনো সেল পাওয়া যায়নি — ন্যূনতম সংখ্যা কমাও বা সময়কাল বাড়াও।" % st["minn"])
    T = len(cells)
    hit = sum(1 for c in cells if abs(c[2]["z"]) >= 2)
    L.append("")
    L.append("⚠️ মোট %d সেল পরীক্ষা হয়েছে। শুধু কপালে ~%d টায় |z|≥2 আসার কথা; এসেছে %d টায়। তাই সবুজ সেলকে চূড়ান্ত না ধরে 'ইঙ্গিত' ধরো — দুই অর্ধেই মিলছে কি না আর অন্য সময়কালে আবার চালিয়ে দেখো।" % (T, int(round(T * 0.0455)), hit))
    L.append("পুরো টেবিল PDF/CSV-তে — প্রতি পেয়ারের আলাদা পাতা।")
    return "\n".join(L)


# ====================================================================== UI
def tick(on, label):
    return ("✅ " if on else "") + label


def text_main():
    ps = ", ".join(pairs.pretty(p) for p in S["pairs"]) or "— (বাছাই করোনি)"
    ms = "শুধু সেম/অপজিট গণনা" + "".join(" + MTG%d" % k for k in sorted(S["mtg"]))
    t = ("🎯 রাউন্ড নাম্বার ব্রেকআউট রিপোর্ট\n\n"
         "একটা ক্যান্ডেল রাউন্ড নাম্বার (শেষে 00) ব্রেক করার পর ১, ২, ৩ … নম্বর ক্যান্ডেল কতবার সেম রঙে যায়, সেটা প্রতিটা পেয়ারের জন্য বের করে। "
         "গ্রিন ব্রেক আর রেড ব্রেক আলাদা। সাথে বেসলাইন (এমনিতেই কতবার ওই রঙ আসে) দিয়ে তুলনা, যাতে বোঝা যায় সত্যিই ঝোঁক আছে কি না।\n\n"
         "⚙️ এখনকার সেটিং:\n• টাইম ফ্রেম: %d মিনিট\n• সময়কাল: %s\n• রাউন্ড নাম্বার: %s\n• ক্যান্ডেল নম্বর: ১ থেকে %d পর্যন্ত\n• MTG: %s\n• আউটপুট: %s\n• ন্যূনতম ব্রেকআউট: %d\n• পেয়ার: %s\n\n"
         "ℹ️ ব্রেক = ক্যান্ডেলের বডি লেভেল পার করেছে (ডাটাবেজে শুধু open/close আছে, তাই শ্যাডো-ছোঁয়া ধরা হয় না)।\n\n"
         "পেয়ার বাছাই করে ▶️ চালাও চাপো।" % (S["tf"], period_label(S["months"]), "শেষ ২ ডিজিট 00" if S["lv"] == 2 else "শেষ ৩ ডিজিট 000",
                                              S["N"], ms, OUT_TX[S["out"]], S["minn"], ps))
    if S["mkt"] == "otc":
        t += "\n\n🧪 মার্কেট: OTC — পুরো ২৪ ঘণ্টা (০০:০০–২৩:৫৯); ডেটা OTC Neon ডাটাবেজ থেকে (একদিন আগের পর্যন্ত)।"
    else:
        t += "\n\n🌍 মার্কেট: রিয়েল — দুপুর ১২:০০ থেকে ২৩:৫৯ (BDT)"
    return t


def render(text):
    if style is not None:
        try:
            return style.fancy(text), "HTML"
        except Exception:  # noqa
            pass
    return text, None


def kb_main():
    mk = [Btn(tick(S["mkt"] == v, lb), callback_data="rb:mk:" + v) for v, lb in (("real", "🌍 রিয়েল মার্কেট"), ("otc", "🧪 OTC মার্কেট"))]
    custom = S["months"] not in PRESETS
    return Markup([
        mk,
        [Btn(tick(S["tf"] == v, "%d মিনিট" % v), callback_data="rb:tf:%d" % v) for v in (1, 3, 5)],
        [Btn(tick(S["months"] == v, period_label(v)), callback_data="rb:mo:%d" % v) for v in PRESETS]
        + [Btn(tick(custom, "✏️ " + period_label(S["months"]) if custom else "✏️"), callback_data="rb:mo:custom")],
        [Btn(tick(S["lv"] == 2, "লেভেল 00"), callback_data="rb:lv:2"), Btn(tick(S["lv"] == 3, "লেভেল 000 (বড়)"), callback_data="rb:lv:3")],
        [Btn(tick(S["N"] == v, "#১–%d" % v), callback_data="rb:N:%d" % v) for v in N_PRESETS],
        [Btn(tick(k in S["mtg"], "MTG%d" % k), callback_data="rb:mtg:%d" % k) for k in (1, 2)]
        + [Btn(tick(S["out"] == v, lb), callback_data="rb:out:" + v) for v, lb in OUT_LB.items()],
        [Btn(tick(S["minn"] == v, "n≥%d" % v), callback_data="rb:min:%d" % v) for v in MIN_PRESETS],
        [Btn("💱 পেয়ার (%d)" % len(S["pairs"]), callback_data="rb:pg:pairs")],
        [Btn("▶️ চালাও", callback_data="rb:run:0")]])


def kb_pairs():
    rows, cur = [], []
    for p in pairs.plist(S["mkt"]):
        cur.append(Btn(tick(p in S["pairs"], pairs.pretty(p)), callback_data="rb:tp:" + p))
        if len(cur) == 3:
            rows.append(cur)
            cur = []
    if cur:
        rows.append(cur)
    rows.append([Btn("সব পেয়ার", callback_data="rb:pall:0"), Btn("পরিষ্কার", callback_data="rb:pclr:0"), Btn("⬅️ ফিরে", callback_data="rb:pg:main")])
    return Markup(rows)


async def show(msg, edit=False):
    t, pm = render(text_main())
    kb = kb_pairs() if S["page"] == "pairs" else kb_main()
    if edit:
        try:
            await msg.edit_message_text(t, reply_markup=kb, parse_mode=pm)
        except BadRequest:
            pass
    else:
        await msg.reply_text(t, reply_markup=kb, parse_mode=pm)


def data_missing(plist):
    if any(not pairs.is_otc(p) for p in plist) and not source.enabled():
        return "DATABASE_URL_1/2/3 সেট করা নেই (রিয়েল মার্কেটের ক্যান্ডেল ডেটাবেজ)।"
    if any(pairs.is_otc(p) for p in plist) and not source.otc_enabled():
        return "OTC_DATABASE_URL_1/2/3 সেট করা নেই (OTC মার্কেটের ক্যান্ডেল ডেটাবেজ)।"
    return None


async def job(chat_id, prog, st):
    async def progress(t):
        try:
            await prog.edit_text(t)
        except BadRequest:
            pass
    miss = data_missing(st["pairs"])
    if miss:
        return await progress("❌ " + miss)
    stamp = dt.datetime.now(pairs.BDT).strftime("%Y%m%d_%H%M")
    days = period_days(st["months"])
    results, nodata = [], []
    bot = D["bot"]()
    try:
        async with D["lock"]:                     # same lock as the scans / engines (Render's small RAM)
            for i, pair in enumerate(st["pairs"]):
                await progress("⏳ রাউন্ড নাম্বার ব্রেকআউট: %d/%d • %s" % (i + 1, len(st["pairs"]), pairs.pretty(pair)))
                now = int(time.time())
                ts, o, c = await asyncio.to_thread(source.load_oc, pair, now - (days + 3) * 86400, now + 86400)
                res = await asyncio.to_thread(analyze, pair, ts, o, c, st["tf"], st["months"], st["N"], st["lv"], st["mtg"])
                if res is None:
                    nodata.append(pairs.pretty(pair))
                else:
                    results.append(res)
            if not results:
                return await progress("❌ কোনো পেয়ারে যথেষ্ট ডেটা পাইনি: %s" % ", ".join(nodata))
            tag = "%s_M%d_%s" % ("roundbreak", st["tf"], stamp)
            head = "🎯 রাউন্ড নাম্বার ব্রেকআউট • %d মিনিট • %s • %d পেয়ার" % (st["tf"], period_label(st["months"]), len(results))
            if st["out"] in ("PDF", "BOTH"):
                await progress("⏳ PDF বানাচ্ছি…")
                bio = await asyncio.to_thread(make_pdf, results, st)
                bio.name = "%s.pdf" % tag
                await bot.send_document(chat_id, bio, caption=head)
            if st["out"] in ("CSV", "BOTH"):
                data = await asyncio.to_thread(make_csv, results)
                await bot.send_document(chat_id, io.BytesIO(data), filename="%s.csv" % tag, caption=head + "\nসব সেল, ন্যূনতম সংখ্যার ফিল্টার ছাড়া")
            await D["send"](chat_id, summary_text(results, st))
    except Exception as e:  # noqa
        log.exception("roundbreak failed")
        return await progress("❌ রিপোর্ট হয়নি: %s" % e)
    try:
        await prog.delete()
    except Exception:  # noqa
        pass
    if nodata:
        await D["send"](chat_id, "ডেটা নেই/কম: %s" % ", ".join(nodata))
    await D["send"](chat_id, "✅ রাউন্ড নাম্বার ব্রেকআউট রিপোর্ট শেষ।")


async def cmd_roundbreak(update, ctx):
    if not D["allowed"](update):
        return await D["deny"](update)
    only = [p for p in (pairs.norm(t) for a in (ctx.args or []) for t in a.replace(",", " ").split()) if p]
    if only:
        S["pairs"] = list(dict.fromkeys(only))
        S["mkt"] = "otc" if pairs.is_otc(only[0]) else "real"
    S["page"], S["wait"] = "main", False
    await show(update.effective_message)


async def on_cb(update, ctx):
    q = update.callback_query
    if not D["allowed"](update):
        return await q.answer("অনুমতি নেই", show_alert=True)
    _, key, val = q.data.split(":", 2)
    if key == "run":
        if not S["pairs"]:
            return await q.answer("আগে অন্তত একটা পেয়ার বাছো", show_alert=True)
        if D["lock"].locked():
            return await q.answer("একটা স্ক্যান চলছে, শেষ হলে চাপো।", show_alert=True)
        await q.answer("শুরু হচ্ছে…")
        prog = await q.message.reply_text("⏳ রাউন্ড নাম্বার ব্রেকআউট শুরু…")
        st = dict(S, pairs=list(S["pairs"]), mtg=sorted(S["mtg"]))
        ctx.application.bot_data["roundbreak_job"] = asyncio.create_task(job(q.message.chat_id, prog, st))
        return
    await q.answer()
    if key == "mk":
        S["mkt"] = "otc" if val == "otc" else "real"
        S["pairs"], S["page"] = [], "main"
    elif key == "pg":
        S["page"] = val
    elif key == "tf":
        S["tf"] = int(val)
    elif key == "mo":
        if val == "custom":
            S["wait"], S["wait_at"] = True, time.time()
            await q.message.reply_text("✏️ কত দিনের রিপোর্ট চাও লেখো:\n• মাস: 7 অথবা 7M\n• দিন: 45D\n• বছর: 1Y\n(সর্বোচ্চ %d দিন)" % MAX_DAYS)
            return
        S["wait"] = False
        S["months"] = int(val)
    elif key == "lv":
        S["lv"] = int(val)
    elif key == "N":
        S["N"] = int(val)
    elif key == "mtg":
        k = int(val)
        S["mtg"] = [x for x in S["mtg"] if x != k] if k in S["mtg"] else sorted(S["mtg"] + [k])
    elif key == "out":
        S["out"] = val
    elif key == "min":
        S["minn"] = int(val)
    elif key == "tp":
        S["pairs"] = [p for p in S["pairs"] if p != val] if val in S["pairs"] else S["pairs"] + [val]
    elif key == "pall":
        S["pairs"] = list(pairs.plist(S["mkt"]))
    elif key == "pclr":
        S["pairs"] = []
    await show(q, edit=True)


async def on_text(update, ctx):
    """Reply to the ✏️ custom-period prompt (own group: everything else passes through)."""
    msg = update.effective_message
    if not msg or not msg.text or not S["wait"]:
        return
    if time.time() - S["wait_at"] > WAIT_SECS:
        S["wait"] = False
        return
    if not D["allowed"](update):
        return
    months = parse_period(msg.text)
    if months is None:
        await msg.reply_text("বুঝিনি। এভাবে লেখো: 7 / 7M / 45D / 1Y (১–%d দিনের মধ্যে)" % MAX_DAYS)
        raise ApplicationHandlerStop
    S["months"], S["wait"], S["page"] = months, False, "main"
    await show(msg)
    raise ApplicationHandlerStop


async def _clear_wait(update, ctx):
    S["wait"] = False


def register(app, send, allowed, deny, lock, bot_getter):
    """Called once from bot.py main(): own command (/roundbreak), callbacks (rb:) and text handler — nothing existing is changed."""
    D.update(send=send, allowed=allowed, deny=deny, lock=lock, bot=bot_getter)
    app.add_handler(CommandHandler("roundbreak", cmd_roundbreak))
    app.add_handler(CallbackQueryHandler(on_cb, pattern=r"^rb:"))
    app.add_handler(CommandHandler(["engine3", "engine4", "engine6", "engine8", "engine9", "engine10", "engine11", "engine12", "engine13", "engine14", "engine15",
                                    "otctest", "realtest", "bugotcchecker", "mtgshift", "csreport"], _clear_wait), group=-16)
    app.add_handler(CallbackQueryHandler(_clear_wait, pattern=r"^(e3|e4|e6|e8|e9|e10|e11|e12|e13|e14|e15|ot|rt|bo|ms|cs):"), group=-16)
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text), group=-17)


COMMAND = BotCommand("roundbreak", "রাউন্ড নাম্বার ব্রেকআউটের পর কয় নম্বর ক্যান্ডেল সেম রঙে যায় (PDF/CSV)")
