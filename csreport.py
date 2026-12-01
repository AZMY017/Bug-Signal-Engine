"""Candle Size Report — /csreport (own file; every engine, /bugotcchecker, /mtgshift, /otctest stay untouched, nothing is imported from them).

What it answers (the same "value" the MT4 CandleSize indicator prints under every candle):
  value = round(candle body / unit)
For every colour + value (e.g. GREEN 16, RED 16, RED 56) it counts what the NEXT candle did: how many times it REVERSED, how many times it
CONTINUED, how many times it was a doji. GREEN and RED are side by side in one table, value by value (counts and %).
Optional (buttons): MTG1 / MTG2 columns (win ratio of a reverse trade / a continue trade with that many martingale steps) and the table for
"2 back-to-back candles of the SAME colour and SAME value".
UNIT (this decides the values): per pair either MANUAL (the unit the MT4 dashboard shows, e.g. NZDCHF 0.000005) or AUTO (same rule as the
indicator's AutoUnit: round 1/2/5 x 10^k so the average candle ~ 50, from the latest 1000 candles of that time frame).
  manual units: built-in NZDCHF_otc = 0.000005 (from the MT4 screenshot) + Render variable CS_UNITS, e.g.  CS_UNITS=NZDCHF-OTC=0.000005,BRLUSD-OTC=0.00001
  the "📏 ইউনিট দেখো" button lists the unit of every pair (auto / manual / smallest price step) so it can be compared with the MT4 dashboards.
Win rules (MTG columns) = engine3 rules: Non-MTG = the entry candle (right after the signal) goes your way; MTG k = the entry or one of the next k candles
goes your way; all wrong = loss; a doji, or a missing candle, is skipped. Time = BDT (UTC+6). Real market entries 12:00-23:59, OTC entries 00:00-23:59.
"""
import asyncio
import csv
import datetime as dt
import html
import io
import logging
import os
import re
import time

import numpy as np
from telegram import BotCommand, InlineKeyboardButton as Btn, InlineKeyboardMarkup as Markup
from telegram.error import BadRequest
from telegram.ext import ApplicationHandlerStop, CallbackQueryHandler, CommandHandler, MessageHandler, filters

import pairs
import tidy
import source

try:
    import style
except Exception:  # noqa
    style = None

log = logging.getLogger("csreport")
OFF = 6 * 3600                          # UTC+6
HOURS_REAL = list(range(12, 24))
HOURS_ALL = list(range(24))
TARGET_AVG = 50.0                       # same as the indicator's TargetAvgValue
MAX_DAYS = 365
WAIT_SECS = 900
PERIOD_DAYS = {1: 30, 2: 60, 3: 90, 6: 180, 12: 365}
PRESETS = (1, 2, 3, 6, 12)
MODE_LB = {0: "নন-MTG", 1: "MTG1", 2: "MTG2"}
MODE_EN = {0: "Non-MTG", 1: "MTG1", 2: "MTG2"}
OUT_LB = {"PDF": "📄 PDF", "CSV": "📊 CSV", "BOTH": "📄+📊 দুটোই"}
OUT_TX = {"PDF": "PDF", "CSV": "CSV", "BOTH": "PDF + CSV"}
MIN_PRESETS = (1, 5, 10, 20)
D = {}                                   # injected by register(): send, allowed, deny, lock, bot
DEFAULT_UNITS = {"NZDCHF_otc": 0.000005}      # from the MT4 screenshot: "CandleSize unit 0.00000500" on NZDCHF-OTCq M1
S = dict(mkt="real", tf=1, months=3, mtg=[], pair2=False, out="PDF", minn=5, pairs=[], page="main", wait=False, wait_at=0.0)


def manual_units():
    """{pair: unit} = built-in list + Render variable CS_UNITS (NZDCHF-OTC=0.000005,EURUSD=0.00005 ...). Read on every use, so a restart applies a change."""
    out = dict(DEFAULT_UNITS)
    for part in os.environ.get("CS_UNITS", "").replace(";", ",").split(","):
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        k = k.strip()
        p = pairs.norm(k) or pairs.norm(k + "-OTC")
        try:
            u = float(v.strip())
        except ValueError:
            continue
        if p and u > 0:
            out[p] = u
    return out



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
    """'4' / '4M' = months, '45D' / '45 দিন' = days, '1Y' = year -> months (number) or None."""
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


# ====================================================================== candles + value (same as the MT4 indicator)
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


def calc_unit(o, c, target=TARGET_AVG):
    """Indicator AutoUnit: average body of the latest <=1000 closed candles -> a round unit (1, 2, 5 x 10^k) so avg value ~ target."""
    body = np.abs(c - o)[:-1][-1000:]
    body = body[body > 0]
    if len(body) < 10:
        return None
    x = float(body.mean()) / target
    if x <= 0:
        return None
    base = 10.0 ** np.floor(np.log10(x))
    m = x / base
    nice = 1 if m < 1.5 else (2 if m < 3.5 else (5 if m < 7.5 else 10))
    return float(nice * base)


def fmt_unit(u):
    return ("%.10f" % u).rstrip("0").rstrip(".") if u < 1 else ("%g" % u)


def _ts_str(local_sec):
    return dt.datetime.fromtimestamp(int(local_sec), dt.timezone.utc).strftime("%Y-%m-%d %H:%M")


# ====================================================================== statistics
def _outcome(sig, dsig, side, k, DD, OK):
    """1 win, -1 loss, 2 skipped (doji / missing candle) for every signal. side 'rev' = trade against the colour, 'cont' = with it."""
    w = -dsig if side == "rev" else dsig
    res = np.zeros(len(sig), np.int8)
    for s in range(k + 1):
        ds, oks = DD[s][sig], OK[s][sig]
        act = res == 0
        res[act & ~oks] = 2
        act = res == 0
        win = act & (ds == w)
        res[win] = 1
        res[act & ~win & (ds == 0)] = 2
    res[res == 0] = -1
    return res


def _group(sig, code, d, DD, OK, mtgs):
    """Counts per code (code = value*2 + (green?1:0), or just 0/1 for 'all values') over the signal candles `sig`:
    n, how many times the next candle reversed / continued / was a doji, and (optional) MTG k wins/losses of a reverse and of a continue trade."""
    if len(sig) == 0:
        return {}
    dsig, csig = d[sig], code[sig]
    d0 = DD[0][sig]
    isrev, iscont, isdj = d0 == -dsig, d0 == dsig, d0 == 0
    R = {(sd, k): _outcome(sig, dsig, sd, k, DD, OK) for sd in ("rev", "cont") for k in mtgs}
    order = np.argsort(csig, kind="stable")
    cs = csig[order]
    uniq, starts = np.unique(cs, return_index=True)
    ends = np.append(starts[1:], len(cs))
    out = {}
    for u, a, b in zip(uniq, starts, ends):
        pos = order[a:b]
        rec = dict(n=int(b - a), rev=int(isrev[pos].sum()), cont=int(iscont[pos].sum()), doji=int(isdj[pos].sum()), m={})
        for key, r in R.items():
            rr = r[pos]
            rec["m"][key] = dict(w=int((rr == 1).sum()), l=int((rr == -1).sum()))
        out[int(u)] = rec
    return out


def analyze(pair, ts, o, c, tf, months, mtgs, pair2=False, unit_fix=None):
    """-> dict with unit and the counts (None when there is not enough data). mtgs = list of MTG steps (1, 2) wanted as extra columns."""
    ts = np.asarray(ts, np.int64)
    o = np.asarray(o, np.float64)
    c = np.asarray(c, np.float64)
    raw = np.abs(c - o)
    raw = raw[np.isfinite(raw) & (raw > 0)]
    tick = float("%.3g" % raw.min()) if len(raw) else None          # smallest price move in the data (tells which values can exist)
    t, op, cl = build_tf(ts, o, c, tf)
    n = len(t)
    if n < 60:
        return None
    auto = calc_unit(op, cl)
    unit = unit_fix or auto
    if not unit:
        return None
    mtgs = sorted(set(k for k in mtgs if k in (1, 2)))
    kmax = max(mtgs) if mtgs else 0
    d = np.sign(cl - op).astype(np.int8)
    v = np.maximum(1, np.floor(np.abs(cl - op) / unit + 0.5)).astype(np.int64)
    step = tf * 60
    days = period_days(months)
    last_day = int(t[-1] // 86400)
    start_t = (last_day - days + 1) * 86400
    hours = HOURS_ALL if pairs.is_otc(pair) else HOURS_REAL

    m1 = n - 1                                          # candidate signal candles 0..n-2 (the entry candle must exist)
    tc, dc, vc = t[:m1], d[:m1], v[:m1]
    DD, OK = [], []
    for s in range(kmax + 1):
        j = np.arange(m1) + 1 + s
        jj = np.minimum(j, n - 1)
        ok = (j < n) & ((t[jj] - tc) == (s + 1) * step)
        DD.append(np.where(ok, d[jj], 0).astype(np.int8))
        OK.append(ok)
    ent = tc + step
    entry_ok = OK[0] & (ent >= start_t) & np.isin((ent % 86400) // 3600, hours)
    single = entry_ok & (dc != 0)
    code_v = vc * 2 + (dc > 0)
    code_all = (dc > 0).astype(np.int64)
    res = dict(pair=pair, tf=tf, months=months, unit=unit, unit_src="manual" if unit_fix else "auto", auto=auto, tick=tick,
               mtgs=mtgs, pair2=pair2, n_candles=int(n), first=_ts_str(start_t)[:10], last=_ts_str(t[-1])[:10], hours=hours)
    sg = np.flatnonzero(single)
    res["days"] = int(np.unique(ent[sg] // 86400).size) if len(sg) else 0
    res["n_single"] = int(len(sg))
    res["single"] = _group(sg, code_v, d, DD, OK, mtgs)
    res["all_single"] = _group(sg, code_all, d, DD, OK, mtgs)
    res["pair2_rows"], res["all_pair2"], res["n_pair2"] = {}, {}, 0
    if pair2:
        dp = np.concatenate(([0], d[:m1 - 1])).astype(np.int8)
        vp = np.concatenate(([0], v[:m1 - 1]))
        tp = np.concatenate(([t[0] - 10 ** 9], t[:m1 - 1]))
        p2 = np.flatnonzero(single & (dp == dc) & (vp == vc) & ((tc - tp) == step))
        res["n_pair2"] = int(len(p2))
        res["pair2_rows"] = _group(p2, code_v, d, DD, OK, mtgs)
        res["all_pair2"] = _group(p2, code_all, d, DD, OK, mtgs)
    return res


def step_note(res):
    """How the smallest price move compares with the unit (values then come in steps of that size)."""
    if not res.get("tick") or not res["unit"]:
        return 0
    return int(round(res["tick"] / res["unit"]))


def pcs(x, n):
    return "%d (%.1f%%)" % (x, 100.0 * x / n) if n else "-"


def mtg_cell(rec, sd, k):
    x = rec["m"].get((sd, k))
    if not x or x["w"] + x["l"] == 0:
        return "-"
    dn = x["w"] + x["l"]
    return "%d/%d (%.1f%%)" % (x["w"], dn, 100.0 * x["w"] / dn)


# ====================================================================== CSV
def make_csv(res):
    out = io.StringIO()
    w = csv.writer(out)
    head = ["context", "colour", "value", "signals", "next_reversed", "next_continued", "next_doji", "reversed_pct", "continued_pct"]
    for k in res["mtgs"]:
        for sd in ("reverse", "continue"):
            head += ["MTG%d_%s_trade_win" % (k, sd), "MTG%d_%s_trade_loss" % (k, sd)]
    w.writerow(head)
    blocks = [("single candle", res["single"])] + ([("2 same colour+value", res["pair2_rows"])] if res["pair2"] else [])
    for lab, rows in blocks:
        for code in sorted(rows):
            rec = rows[code]
            n = rec["n"]
            row = [lab, "GREEN" if code & 1 else "RED", code >> 1, n, rec["rev"], rec["cont"], rec["doji"],
                   "%.1f" % (100.0 * rec["rev"] / n) if n else "", "%.1f" % (100.0 * rec["cont"] / n) if n else ""]
            for k in res["mtgs"]:
                for sd in ("rev", "cont"):
                    x = rec["m"][(sd, k)]
                    row += [x["w"], x["l"]]
            w.writerow(row)
    return out.getvalue().encode("utf-8-sig")


# ====================================================================== PDF (English text, Helvetica like engine3)
def make_pdf(res):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    NAVY, LINE, ZEBRA = colors.Color(0.12, 0.2, 0.36), colors.Color(0.7, 0.72, 0.76), colors.Color(0.96, 0.97, 0.98)
    GREEN, RED = colors.Color(0.1, 0.5, 0.2), colors.Color(0.72, 0.12, 0.12)
    h1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=14, leading=17, textColor=NAVY)
    h2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=10.5, leading=13, textColor=NAVY, spaceBefore=6, spaceAfter=3)
    p9 = ParagraphStyle("p9", fontName="Helvetica", fontSize=8.2, leading=10.6)
    page = landscape(A4)
    M = 20
    mtgs, minn = res["mtgs"], res["minn"]

    def table(rows_by_code, title):
        codes = sorted(set(c >> 1 for c in rows_by_code))
        data = []
        for val in codes:
            g, r = rows_by_code.get(val * 2 + 1), rows_by_code.get(val * 2)
            if max(g["n"] if g else 0, r["n"] if r else 0) < minn:
                continue
            data.append((val, g, r))
        if not data:
            return [Paragraph(title, h2), Paragraph("No value has %d or more signals (lower the minimum)." % minn, p9)]
        r0 = ["Value", "GREEN candle - what the NEXT candle did", "", "", "", "RED candle - what the NEXT candle did", "", "", ""]
        r1 = ["", "Signals", "Reversed", "Continued", "Doji", "Signals", "Reversed", "Continued", "Doji"]
        widths = [38, 40, 70, 70, 30, 40, 70, 70, 30]
        for k in mtgs:
            r0 += ["MTG%d - wins / decided (win ratio) within MTG%d" % (k, k), "", "", ""]
            r1 += ["GREEN\nreverse trade", "GREEN\ncontinue trade", "RED\nreverse trade", "RED\ncontinue trade"]
            widths += [96, 96, 96, 96]
        rows = [r0, r1]
        st = [("BACKGROUND", (0, 0), (0, 1), NAVY), ("BACKGROUND", (1, 0), (4, 1), GREEN), ("BACKGROUND", (5, 0), (8, 1), RED),
              ("TEXTCOLOR", (0, 0), (-1, 1), colors.white), ("FONTNAME", (0, 0), (-1, 1), "Helvetica-Bold"),
              ("FONTSIZE", (0, 0), (-1, -1), 6.9 if mtgs else 7.6), ("FONTNAME", (0, 2), (-1, -1), "Helvetica"), ("ALIGN", (0, 0), (-1, -1), "CENTER"),
              ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("GRID", (0, 0), (-1, -1), 0.4, LINE),
              ("TOPPADDING", (0, 0), (-1, -1), 1.8), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.8),
              ("SPAN", (0, 0), (0, 1)), ("SPAN", (1, 0), (4, 0)), ("SPAN", (5, 0), (8, 0))]
        for i in range(len(mtgs)):
            c0 = 9 + 4 * i
            st += [("SPAN", (c0, 0), (c0 + 3, 0)), ("BACKGROUND", (c0, 0), (c0 + 1, 1), GREEN), ("BACKGROUND", (c0 + 2, 0), (c0 + 3, 1), RED),
                   ("TEXTCOLOR", (c0, 0), (c0 + 3, 1), colors.white)]
        for i, (val, g, r) in enumerate(data):
            row = [val]
            for rec in (g, r):
                if rec:
                    row += [rec["n"], pcs(rec["rev"], rec["n"]), pcs(rec["cont"], rec["n"]), rec["doji"]]
                else:
                    row += ["-", "-", "-", "-"]
            for k in mtgs:
                for rec in (g, r):
                    for sd in ("rev", "cont"):
                        row.append(mtg_cell(rec, sd, k) if rec else "-")
            rows.append(row)
            ri = 2 + i
            st += [("FONTNAME", (0, ri), (0, ri), "Helvetica-Bold")]
            for rec, c0 in ((g, 1), (r, 5)):
                if rec and rec["rev"] != rec["cont"]:
                    cc = c0 + 1 if rec["rev"] > rec["cont"] else c0 + 2
                    st.append(("FONTNAME", (cc, ri), (cc, ri), "Helvetica-Bold"))
                    st.append(("BACKGROUND", (cc, ri), (cc, ri), colors.Color(0.9, 0.95, 0.88)))
            if i % 2 == 1:
                st.append(("BACKGROUND", (0, ri), (0, ri), ZEBRA))
        sc = (page[0] - 2 * M) / float(sum(widths))
        t = Table(rows, repeatRows=2, colWidths=[w_ * sc for w_ in widths])
        t.setStyle(TableStyle(st))
        return [Paragraph(title, h2), t]

    story = [Paragraph("%s  -  Candle Size Report  (M%d)" % (pairs.pretty(res["pair"]), res["tf"]), h1)]
    stp = step_note(res)
    story.append(Paragraph(
        "Period: %s to %s  (%d trading days, last %s)   |   Entry hours %02d:00-23:59 BDT (UTC+6)   |   Unit: <b>%s</b> (%s)   |   Candles of M%d: %d" % (
            res["first"], res["last"], res["days"], period_label_en(res["months"]), res["hours"][0], fmt_unit(res["unit"]),
            "set by hand" if res["unit_src"] == "manual" else "automatic, same rule as the MT4 indicator", res["tf"], res["n_candles"]), p9))
    note = ("<b>How to read:</b> Value = candle body / unit, the same number the MT4 CandleSize indicator prints under the candle. "
            "Example: row <b>16</b>, GREEN side: every time a GREEN candle with value 16 closed, the NEXT candle <b>Reversed</b> (went RED) that many times, "
            "<b>Continued</b> (went GREEN) that many times, or was a <b>Doji</b> (open = close). The %% is out of the Signals of that row; the bigger side is bold. "
            "The RED side is the same for RED candles (reversed = the next candle went GREEN). Rows with fewer than %d signals on both sides are left out of the PDF (the CSV has all)." % minn)
    if stp >= 2:
        note += " <b>Note:</b> the smallest price move in the data is %s = about %d units, so values come in steps of ~%d (e.g. 2, 4, 6 ...)." % (
            "%g" % res["tick"], stp, stp)
    story.append(Paragraph(note, p9))
    story.append(Spacer(1, 4))

    # ---- overall counts
    ov = [["All values together", "Signals", "Reversed", "Continued", "Doji"]]
    for code, lab in ((1, "After a GREEN candle"), (0, "After a RED candle")):
        rec = res["all_single"].get(code)
        if rec:
            ov.append([lab, rec["n"], pcs(rec["rev"], rec["n"]), pcs(rec["cont"], rec["n"]), pcs(rec["doji"], rec["n"])])
    if res["pair2"]:
        for code, lab in ((1, "After 2 GREEN candles, same value"), (0, "After 2 RED candles, same value")):
            rec = res["all_pair2"].get(code)
            if rec:
                ov.append([lab, rec["n"], pcs(rec["rev"], rec["n"]), pcs(rec["cont"], rec["n"]), pcs(rec["doji"], rec["n"])])
    t0 = Table(ov, colWidths=[170, 60, 100, 100, 90], hAlign="LEFT")
    t0.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                            ("FONTSIZE", (0, 0), (-1, -1), 8), ("GRID", (0, 0), (-1, -1), 0.4, LINE), ("ALIGN", (1, 0), (-1, -1), "CENTER")]))
    story.append(t0)
    story += table(res["single"], "After ONE candle - GREEN and RED side by side, value by value")
    if res["pair2"]:
        story.append(PageBreak())
        story += table(res["pair2_rows"], "After TWO back-to-back candles with the SAME colour and the SAME value")
    bio = io.BytesIO()
    doc = SimpleDocTemplate(bio, pagesize=page, leftMargin=M, rightMargin=M, topMargin=M, bottomMargin=M,
                            title="%s M%d candle size report" % (res["pair"], res["tf"]))
    doc.build(story)
    bio.seek(0)
    return bio


# ====================================================================== Telegram text (Bengali)
def summary_text(res):
    L = ["📊 %s • %d মিনিট • %s (%s → %s) • %d ট্রেডিং-দিন" % (pairs.pretty(res["pair"]), res["tf"], period_label(res["months"]), res["first"], res["last"], res["days"]),
         "📏 ইউনিট: %s (%s)%s" % (fmt_unit(res["unit"]), "হাতে দেওয়া" if res["unit_src"] == "manual" else "অটো — ইন্ডিকেটরের নিয়মে",
                                  " • মান ~%d-এর ধাপে আসবে (দামের ক্ষুদ্রতম ধাপ ÷ ইউনিট)" % step_note(res) if step_note(res) >= 2 else ""), ""]
    for code, lab in ((1, "🟢 গ্রিন ক্যান্ডেলের পর"), (0, "🔴 রেড ক্যান্ডেলের পর")):
        rec = res["all_single"].get(code)
        if rec and rec["n"]:
            L.append("%s (সব মান মিলিয়ে, n=%d): রিভার্স %d • কন্টিনিউ %d • ডোজি %d" % (lab, rec["n"], rec["rev"], rec["cont"], rec["doji"]))
    L.append("")
    L.append("প্রতিটা মানের আলাদা গণনা PDF/CSV-তে — গ্রিন আর রেড পাশাপাশি।")
    return "\n".join(L)


# ====================================================================== UI
def tick(on, label):
    return ("✅ " if on else "") + label


def text_main():
    ps = ", ".join(pairs.pretty(p) for p in S["pairs"]) or "— (বাছাই করোনি)"
    ms = ("শুধু রিভার্স/কন্টিনিউ গণনা" + "".join(" + MTG%d কলাম" % k for k in sorted(S["mtg"]))) 
    man = manual_units()
    mu = ", ".join("%s %s" % (pairs.pretty(p), fmt_unit(u)) for p, u in sorted(man.items()))
    t = ("🔢 ক্যান্ডেল সাইজ রিপোর্ট\n\n"
         "ইন্ডিকেটর চার্টে যে মান দেখায় (যেমন 16, 56, 184) ঠিক সেই মান ধরে গোনে: গ্রিন ক্যান্ডেলে 16 আসার পর পরের ক্যান্ডেল কতবার রিভার্স করল, কতবার কন্টিনিউ করল। "
         "রেডের জন্যও একই — গ্রিন আর রেড পাশাপাশি, মান ধরে ধরে।\n\n"
         "⚙️ এখনকার সেটিং:\n• টাইম ফ্রেম: %d মিনিট\n• সময়কাল: %s\n• MTG: %s\n• পরপর ২টা একই রঙ+মান: %s\n• আউটপুট: %s\n• ন্যূনতম নমুনা: %d সিগন্যাল\n• পেয়ার: %s\n\n"
         "ℹ️ ইউনিট ঠিক করে মান। হাতে দেওয়া ইউনিট: %s। বাকি পেয়ারে অটো (ইন্ডিকেটরের নিয়মে)। "
         "📏 ইউনিট দেখো বাটনে প্রতি পেয়ারের ইউনিট দেখা যাবে — MT4 ড্যাশবোর্ডের সাথে মিলিয়ে নিও।\n\n"
         "পেয়ার বাছাই করে ▶️ চালাও চাপো।" % (
             S["tf"], period_label(S["months"]), ms, "চালু" if S["pair2"] else "বন্ধ", OUT_TX[S["out"]], S["minn"], ps, mu or "নেই"))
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
    mk = [Btn(tick(S["mkt"] == v, lb), callback_data="cs:mk:" + v) for v, lb in (("real", "🌍 রিয়েল মার্কেট"), ("otc", "🧪 OTC মার্কেট"))]
    custom = S["months"] not in PRESETS
    return Markup([
        mk,
        [Btn(tick(S["tf"] == v, "%d মিনিট" % v), callback_data="cs:tf:%d" % v) for v in (1, 3, 5)],
        [Btn(tick(S["months"] == v, period_label(v)), callback_data="cs:mo:%d" % v) for v in PRESETS]
        + [Btn(tick(custom, "✏️ " + period_label(S["months"]) if custom else "✏️"), callback_data="cs:mo:custom")],
        [Btn(tick(k in S["mtg"], "MTG%d কলাম" % k), callback_data="cs:mtg:%d" % k) for k in (1, 2)]
        + [Btn(tick(S["pair2"], "২টা একই মান"), callback_data="cs:p2:0")],
        [Btn(tick(S["out"] == v, lb), callback_data="cs:out:" + v) for v, lb in OUT_LB.items()],
        [Btn(tick(S["minn"] == v, "n≥%d" % v), callback_data="cs:min:%d" % v) for v in MIN_PRESETS],
        [Btn("💱 পেয়ার (%d)" % len(S["pairs"]), callback_data="cs:pg:pairs"), Btn("📏 ইউনিট দেখো", callback_data="cs:units:0")],
        [Btn("▶️ চালাও", callback_data="cs:run:0")]])


def kb_pairs():
    rows, cur = [], []
    for p in pairs.plist(S["mkt"]):
        cur.append(Btn(tick(p in S["pairs"], pairs.pretty(p)), callback_data="cs:tp:" + p))
        if len(cur) == 3:
            rows.append(cur)
            cur = []
    if cur:
        rows.append(cur)
    rows.append([Btn("সব পেয়ার", callback_data="cs:pall:0"), Btn("পরিষ্কার", callback_data="cs:pclr:0"), Btn("⬅️ ফিরে", callback_data="cs:pg:main")])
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
    nodata = []
    bot = D["bot"]()
    man = manual_units()
    try:
        async with D["lock"]:                     # same lock as the scans / engines (Render's small RAM)
            for i, pair in enumerate(st["pairs"]):
                await progress("⏳ ক্যান্ডেল সাইজ রিপোর্ট: %d/%d • %s" % (i + 1, len(st["pairs"]), pairs.pretty(pair)))
                now = int(time.time())
                ts, o, c = await asyncio.to_thread(source.load_oc, pair, now - (max(days, 7) + 3) * 86400, now + 86400)
                res = await asyncio.to_thread(analyze, pair, ts, o, c, st["tf"], st["months"], st["mtg"], st["pair2"], man.get(pair))
                if res is None or not res["n_single"]:
                    nodata.append(pairs.pretty(pair))
                    continue
                res["minn"] = st["minn"]
                tag = "%s_M%d_%s" % (pair, st["tf"], stamp)
                head = "📊 %s • %d মিনিট • %s (%s → %s) • ইউনিট %s" % (pairs.pretty(pair), st["tf"], period_label(st["months"]), res["first"], res["last"], fmt_unit(res["unit"]))
                if st["out"] in ("PDF", "BOTH"):
                    await progress("⏳ PDF বানাচ্ছি: %s" % pairs.pretty(pair))
                    bio = await asyncio.to_thread(make_pdf, res)
                    bio.name = "csreport_%s.pdf" % tag
                    await bot.send_document(chat_id, bio, caption=head[:1000])
                if st["out"] in ("CSV", "BOTH"):
                    data = await asyncio.to_thread(make_csv, res)
                    await bot.send_document(chat_id, io.BytesIO(data), filename="csreport_%s.csv" % tag, caption=head[:1000] + "\nপুরো তালিকা (সব মান, ন্যূনতম নমুনার ফিল্টার ছাড়া)")
                await D["send"](chat_id, summary_text(res))
    except Exception as e:  # noqa
        log.exception("csreport failed")
        return await progress("❌ ক্যান্ডেল সাইজ রিপোর্ট হয়নি: %s" % e)
    try:
        await prog.delete()
    except Exception:  # noqa
        pass
    if nodata:
        await D["send"](chat_id, "ডেটা নেই/কম: %s" % ", ".join(nodata))
    await D["send"](chat_id, "✅ ক্যান্ডেল সাইজ রিপোর্ট শেষ।")


async def units_job(chat_id, prog, st):
    """Lists the unit of every pair: AUTO (indicator's rule on the bot's data), MANUAL (if set) and the smallest price move (-> value step)."""
    plist = st["pairs"] or list(pairs.plist(st["mkt"]))
    miss = data_missing(plist)
    if miss:
        return await prog.edit_text("❌ " + miss)
    man = manual_units()
    rows = []
    try:
        async with D["lock"]:
            for i, pair in enumerate(plist):
                try:
                    await prog.edit_text("⏳ ইউনিট হিসাব: %d/%d • %s" % (i + 1, len(plist), pairs.pretty(pair)))
                except BadRequest:
                    pass
                now = int(time.time())
                ts, o, c = await asyncio.to_thread(source.load_oc, pair, now - 6 * 86400, now + 86400)
                t, op, cl = build_tf(ts, o, c, st["tf"])
                auto = calc_unit(op, cl) if len(t) >= 60 else None
                raw = np.abs(np.asarray(c, float) - np.asarray(o, float))
                raw = raw[np.isfinite(raw) & (raw > 0)]
                tk = float("%.3g" % raw.min()) if len(raw) else None
                use = man.get(pair) or auto
                stp = int(round(tk / use)) if (tk and use) else 0
                rows.append((pairs.pretty(pair), fmt_unit(auto) if auto else "-", fmt_unit(man[pair]) if pair in man else "-", ("%g" % tk) if tk else "-", stp or "-"))
    except Exception as e:  # noqa
        log.exception("csreport units failed")
        return await prog.edit_text("❌ ইউনিট বের হয়নি: %s" % e)
    w0 = max(len(r[0]) for r in rows) if rows else 8
    lines = ["%s  %-11s %-10s %-9s %s" % ("পেয়ার".ljust(w0), "অটো", "হাতে", "ক্ষুদ্র-ধাপ", "মান-ধাপ")]
    lines += ["%s  %-11s %-10s %-9s %s" % (r[0].ljust(w0), r[1], r[2], r[3], r[4]) for r in rows]
    head = ("📏 ইউনিট তালিকা (%d মিনিট, %s)\nঅটো = ইন্ডিকেটরের নিয়মে বটের ডেটা থেকে • হাতে = ম্যানুয়াল ইউনিট (থাকলে সেটাই ব্যবহার হয়) • "
            "মান-ধাপ = ক্ষুদ্রতম দামের ধাপ ÷ ইউনিট (2 মানে মান 2, 4, 6… এভাবে আসবে)\nMT4 ড্যাশবোর্ডের \"CandleSize unit …\"-এর সাথে মিলিয়ে নিও। না মিললে MT4-র ইউনিটটা আমাকে পাঠাও, বা Render-এ CS_UNITS দাও "
            "(যেমন CS_UNITS=NZDCHF-OTC=0.000005,BRLUSD-OTC=0.00001)।" % (st["tf"], "OTC" if st["mkt"] == "otc" else "রিয়েল"))
    try:
        await prog.delete()
    except Exception:  # noqa
        pass
    await D["send"](chat_id, head)
    chunk = []
    for ln in lines:
        chunk.append(ln)
        if sum(len(x) + 1 for x in chunk) > 3300:
            await D["send"](chat_id, "<pre>" + html.escape("\n".join(chunk)) + "</pre>", parse_mode="HTML")
            chunk = []
    if chunk:
        await D["send"](chat_id, "<pre>" + html.escape("\n".join(chunk)) + "</pre>", parse_mode="HTML")


async def cmd_csreport(update, ctx):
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
    if key in ("run", "units"):
        if key == "run" and not S["pairs"]:
            return await q.answer("আগে অন্তত একটা পেয়ার বাছো", show_alert=True)
        if D["lock"].locked():
            return await q.answer("একটা স্ক্যান চলছে, শেষ হলে চাপো।", show_alert=True)
        await q.answer("শুরু হচ্ছে…")
        prog = await q.message.reply_text("⏳ ক্যান্ডেল সাইজ %s শুরু…" % ("রিপোর্ট" if key == "run" else "ইউনিট হিসাব"))
        st = dict(S, pairs=list(S["pairs"]), mtg=sorted(S["mtg"]))
        ctx.application.bot_data["csreport_job"] = asyncio.create_task((job if key == "run" else units_job)(q.message.chat_id, prog, st))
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
            await tidy.ask(q, S, "✏️ কত দিনের রিপোর্ট চাও লেখো:\n• মাস: 7 অথবা 7M\n• দিন: 45D\n• বছর: 1Y\n(সর্বোচ্চ %d দিন)" % MAX_DAYS)
            return
        S["wait"] = False
        S["months"] = int(val)
    elif key == "mtg":
        k = int(val)
        S["mtg"] = [x for x in S["mtg"] if x != k] if k in S["mtg"] else sorted(S["mtg"] + [k])
    elif key == "p2":
        S["pair2"] = not S["pair2"]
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
    """Reply to the ✏️ custom-period prompt (group -15: everything else passes through)."""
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
        await tidy.err(msg, S, "বুঝিনি। এভাবে লেখো: 7 / 7M / 45D / 1Y (১–%d দিনের মধ্যে)" % MAX_DAYS)
        raise ApplicationHandlerStop
    S["months"], S["wait"], S["page"] = months, False, "main"
    t, pm = render(text_main())
    await tidy.finish(msg, S, t, kb_pairs() if S["page"] == "pairs" else kb_main(), pm)
    raise ApplicationHandlerStop


async def _clear_wait(update, ctx):
    """Another engine's command / button was used: forget a pending ✏️ prompt (does not stop the other handler)."""
    S["wait"] = False
    await tidy.drop(ctx.bot, S)


def register(app, send, allowed, deny, lock, bot_getter):
    """Called once from bot.py main(): own command (/csreport), callbacks (cs:) and text handler — nothing existing is changed."""
    D.update(send=send, allowed=allowed, deny=deny, lock=lock, bot=bot_getter)
    app.add_handler(CommandHandler("csreport", cmd_csreport))
    app.add_handler(CallbackQueryHandler(on_cb, pattern=r"^cs:"))
    app.add_handler(CommandHandler(["engine3", "engine4", "engine6", "engine8", "engine9", "engine10", "engine11", "engine12", "engine13", "engine14", "engine15",
                                    "otctest", "realtest", "bugotcchecker", "mtgshift", "roundbreak"], _clear_wait), group=-14)
    app.add_handler(CallbackQueryHandler(_clear_wait, pattern=r"^(e3|e4|e6|e8|e9|e10|e11|e12|e13|e14|e15|ot|rt|bo|ms|rb):"), group=-14)
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text), group=-15)


COMMAND = BotCommand("csreport", "ক্যান্ডেল সাইজ রিপোর্ট: কোন মানের পর পরের ক্যান্ডেল রিভার্স/কন্টিনিউ (PDF/CSV)")
