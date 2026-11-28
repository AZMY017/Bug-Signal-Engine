"""Candle Size Report — /csreport (own file; every engine, /bugotcchecker, /mtgshift, /otctest stay untouched, nothing is imported from them).

What it answers (the same "value" the MT4 CandleSize indicator prints under every candle):
  value = round(candle body / unit)  — the unit is picked per pair exactly like the indicator's AutoUnit
          (round 1/2/5 x 10^k so that the average candle ~ 50, taken from the latest 1000 candles of that time frame).
For every (colour, value) — e.g. "GREEN 10", "RED 10" — and for every "2 back-to-back candles of the SAME colour and SAME value"
(the new MT4 B2B reversal indicator) the report shows what the NEXT candle did:
  * Reverse / Continue / Doji share of the very next candle,
  * a REVERSE trade (trade against the colour) and a CONTINUE trade (trade with the colour):
        win ratio per mode (Non-MTG, MTG1, MTG2 — only the modes you tick) and the longest back-to-back loss run (+ when it first happened).
Win rules = engine3 rules: Non-MTG = the entry candle (the candle right after the signal) goes your way; MTG k = the entry or one of the
next k candles goes your way (every earlier one wrong); all wrong = loss; a doji, or a missing candle, is skipped (not a win, not a loss).
Time = BDT (UTC+6). Real market entries 12:00-23:59, OTC entries 00:00-23:59 (same rule as the other engines).
Settings (buttons): Real / OTC, time frame 1/3/5, period, MTG (multi-select), output PDF / CSV / both, minimum samples, pairs (several pairs = several PDFs).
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
MIN_PRESETS = (10, 20, 30, 50)
D = {}                                   # injected by register(): send, allowed, deny, lock, bot
S = dict(mkt="real", tf=1, months=3, mtg=[0, 1], out="PDF", minn=20, pairs=[], page="main", wait=False, wait_at=0.0)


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


def _longest_run(vals):
    """vals: int8 array of -1 (loss) / 1 (win) without skips -> (longest loss run, index where its first run starts or -1)."""
    if len(vals) == 0:
        return 0, -1
    a = np.concatenate(([0], (vals == -1).astype(np.int8), [0]))
    dd = np.diff(a)
    st, en = np.flatnonzero(dd == 1), np.flatnonzero(dd == -1)
    if len(st) == 0:
        return 0, -1
    ln = en - st
    j = int(np.argmax(ln))
    return int(ln[j]), int(st[j])


def _group(sig, code, d, DD, OK, ent, modes):
    """Statistics per code (code = value*2 + (green?1:0), or just 0/1 for 'all values') over the signal candles `sig`."""
    if len(sig) == 0:
        return {}
    dsig, csig, tsig = d[sig], code[sig], ent[sig]
    d0 = DD[0][sig]
    isrev, iscont, isdj = d0 == -dsig, d0 == dsig, d0 == 0
    R = {(sd, k): _outcome(sig, dsig, sd, k, DD, OK) for sd in ("rev", "cont") for k in modes}
    order = np.argsort(csig, kind="stable")
    cs = csig[order]
    uniq, starts = np.unique(cs, return_index=True)
    ends = np.append(starts[1:], len(cs))
    out = {}
    for u, a, b in zip(uniq, starts, ends):
        pos = order[a:b]
        rec = dict(n=int(b - a), rev=int(isrev[pos].sum()), cont=int(iscont[pos].sum()), doji=int(isdj[pos].sum()), m={})
        for (sd, k), r in R.items():
            rr = r[pos]
            keep = rr != 2
            w, l = int((rr == 1).sum()), int((rr == -1).sum())
            run, at = _longest_run(rr[keep])
            when = _ts_str(tsig[pos[keep][at]]) if at >= 0 else ""
            rec["m"][(sd, k)] = dict(w=w, l=l, b2b=run, when=when)
        out[int(u)] = rec
    return out


def analyze(pair, ts, o, c, tf, months, modes, minn):
    """-> dict with unit, dates, and statistics (None when there is not enough data)."""
    t, op, cl = build_tf(ts, o, c, tf)
    n = len(t)
    if n < 60:
        return None
    unit = calc_unit(op, cl)
    if not unit:
        return None
    modes = sorted(set(modes)) or [0]
    kmax = modes[-1]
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
    dp = np.concatenate(([0], d[:m1 - 1])).astype(np.int8)
    vp = np.concatenate(([0], v[:m1 - 1]))
    tp = np.concatenate(([t[0] - 10 ** 9], t[:m1 - 1]))
    single = entry_ok & (dc != 0)
    pair2 = single & (dp == dc) & (vp == vc) & ((tc - tp) == step)
    code_v = vc * 2 + (dc > 0)
    code_all = (dc > 0).astype(np.int64)
    res = dict(pair=pair, tf=tf, months=months, unit=unit, modes=modes, minn=minn, n_candles=int(n),
               first=_ts_str(start_t)[:10], last=_ts_str(t[-1])[:10], hours=hours, otc=pairs.is_otc(pair))
    sg, p2 = np.flatnonzero(single), np.flatnonzero(pair2)
    res["days"] = int(np.unique(ent[sg] // 86400).size) if len(sg) else 0
    res["single"] = _group(sg, code_v, d, DD, OK, ent, modes)
    res["pair2"] = _group(p2, code_v, d, DD, OK, ent, modes)
    res["all_single"] = _group(sg, code_all, d, DD, OK, ent, modes)
    res["all_pair2"] = _group(p2, code_all, d, DD, OK, ent, modes)
    res["n_single"], res["n_pair2"] = int(len(sg)), int(len(p2))
    return res


def wr(rec, sd, k):
    x = rec["m"][(sd, k)]
    dn = x["w"] + x["l"]
    return (100.0 * x["w"] / dn) if dn else None, dn


def _name(kind, code):
    col = "GREEN" if code & 1 else "RED"
    return ("2x%s" % col if kind == "pair2" else col) + " %d" % (code >> 1)


def top_list(res, limit=25):
    """Best contexts by win ratio of the highest selected mode (decided signals >= minn)."""
    k = res["modes"][-1]
    rows = []
    for kind in ("single", "pair2"):
        for code, rec in res[kind].items():
            for sd in ("rev", "cont"):
                p, dn = wr(rec, sd, k)
                if p is None or dn < res["minn"]:
                    continue
                rows.append((p, dn, kind, code, sd, rec))
    rows.sort(key=lambda r: (-r[0], -r[1]))
    return rows[:limit]


# ====================================================================== CSV
def make_csv(res):
    out = io.StringIO()
    w = csv.writer(out)
    head = ["context", "colour", "value", "signals", "next_reverse", "next_continue", "next_doji"]
    for k in res["modes"]:
        for sd in ("rev", "cont"):
            nm = "%s_%s" % (MODE_EN[k], "reverse" if sd == "rev" else "continue")
            head += [nm + "_win", nm + "_loss", nm + "_win_pct", nm + "_max_b2b_loss", nm + "_b2b_first_when"]
    w.writerow(head)
    for kind, lab in (("single", "single candle"), ("pair2", "2 same colour+value")):
        for code in sorted(res[kind]):
            rec = res[kind][code]
            row = [lab, "GREEN" if code & 1 else "RED", code >> 1, rec["n"], rec["rev"], rec["cont"], rec["doji"]]
            for k in res["modes"]:
                for sd in ("rev", "cont"):
                    x = rec["m"][(sd, k)]
                    p, _dn = wr(rec, sd, k)
                    row += [x["w"], x["l"], "" if p is None else "%.1f" % p, x["b2b"], x["when"]]
            w.writerow(row)
    return out.getvalue().encode("utf-8-sig")


# ====================================================================== PDF (English text, Helvetica like engine3)
def _cell(rec, sd, k):
    p, dn = wr(rec, sd, k)
    if p is None:
        return "-"
    x = rec["m"][(sd, k)]
    return "%.1f%%  (L%d)" % (p, x["b2b"])


def make_pdf(res):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

    NAVY, LINE, ZEBRA = colors.Color(0.12, 0.2, 0.36), colors.Color(0.7, 0.72, 0.76), colors.Color(0.96, 0.97, 0.98)
    GREEN, RED = colors.Color(0.1, 0.55, 0.2), colors.Color(0.75, 0.12, 0.12)
    GOOD, BAD = colors.Color(0.82, 0.94, 0.82), colors.Color(0.98, 0.86, 0.86)
    h1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=14, leading=17, textColor=NAVY)
    h2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=10.5, leading=13, textColor=NAVY, spaceBefore=6, spaceAfter=3)
    p9 = ParagraphStyle("p9", fontName="Helvetica", fontSize=8, leading=10.2)
    page = landscape(A4)
    M = 20
    modes, minn = res["modes"], res["minn"]
    nm = len(modes)
    cols_w = [52, 42, 44, 44, 40] + [100] * (2 * nm)
    scale = (page[0] - 2 * M) / float(sum(cols_w))
    cols_w = [x * scale for x in cols_w]

    def head_rows():
        r0 = ["Value", "Signals", "Next candle (share)", "", ""]
        r1 = ["", "", "Reverse", "Continue", "Doji"]
        for k in modes:
            r0 += [MODE_EN[k] + "  (win %  /  longest loss run L)", ""]
            r1 += ["REVERSE trade", "CONTINUE trade"]
        return [r0, r1]

    def base_style(nrows):
        st = [("BACKGROUND", (0, 0), (-1, 1), NAVY), ("TEXTCOLOR", (0, 0), (-1, 1), colors.white),
              ("FONTNAME", (0, 0), (-1, 1), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 7.2),
              ("FONTNAME", (0, 2), (-1, -1), "Helvetica"), ("ALIGN", (0, 0), (-1, -1), "CENTER"),
              ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("GRID", (0, 0), (-1, -1), 0.4, LINE),
              ("TOPPADDING", (0, 0), (-1, -1), 1.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6),
              ("SPAN", (0, 0), (0, 1)), ("SPAN", (1, 0), (1, 1)), ("SPAN", (2, 0), (4, 0))]
        for i in range(nm):
            st.append(("SPAN", (5 + 2 * i, 0), (6 + 2 * i, 0)))
        for r in range(2, nrows):
            if r % 2 == 1:
                st.append(("BACKGROUND", (0, r), (-1, r), ZEBRA))
        return st

    def data_row(label, rec):
        n = rec["n"]
        pc = lambda x: "%.1f%%" % (100.0 * x / n) if n else "-"  # noqa: E731
        row = [label, n, pc(rec["rev"]), pc(rec["cont"]), pc(rec["doji"])]
        for k in modes:
            row += [_cell(rec, "rev", k), _cell(rec, "cont", k)]
        return row

    def shade(style, r, rec):
        for i, k in enumerate(modes):
            for j, sd in enumerate(("rev", "cont")):
                p, dn = wr(rec, sd, k)
                if p is None:
                    continue
                c = 5 + 2 * i + j
                if p >= 80:
                    style.append(("BACKGROUND", (c, r), (c, r), GOOD))
                    style.append(("FONTNAME", (c, r), (c, r), "Helvetica-Bold"))
                elif p < 50:
                    style.append(("BACKGROUND", (c, r), (c, r), BAD))

    def table(rows_data, label_col_color=None):
        rows = head_rows() + [r for r, _rec in rows_data]
        st = base_style(len(rows))
        for i, (_r, rec) in enumerate(rows_data):
            shade(st, 2 + i, rec)
            if label_col_color is not None:
                st.append(("TEXTCOLOR", (0, 2 + i), (0, 2 + i), label_col_color))
                st.append(("FONTNAME", (0, 2 + i), (0, 2 + i), "Helvetica-Bold"))
        t = Table(rows, repeatRows=2, colWidths=cols_w)
        t.setStyle(TableStyle(st))
        return t

    story = [Paragraph("%s  -  Candle Size Report  (M%d)" % (pairs.pretty(res["pair"]), res["tf"]), h1)]
    story.append(Paragraph(
        "Period: %s to %s  (%d trading days, last %s)   |   Entry hours %02d:00-23:59 BDT (UTC+6)   |   Unit: %s  (value = candle body / unit, same as the MT4 CandleSize indicator)   |   "
        "Modes: %s   |   Minimum signals per row: %d" % (
            res["first"], res["last"], res["days"], period_label_en(res["months"]), res["hours"][0], fmt_unit(res["unit"]),
            ", ".join(MODE_EN[k] for k in modes), minn), p9))
    story.append(Paragraph(
        "<b>How to read:</b> a signal is a closed candle (or a pair of back-to-back candles with the same colour and the same value). The <b>next candle</b> is the entry candle. "
        "<b>REVERSE trade</b> = you trade against the colour of the signal candle(s) (after GREEN you sell, after RED you buy). <b>CONTINUE trade</b> = you trade with the colour. "
        "<b>Non-MTG</b> win = the entry candle goes your way. <b>MTG1</b> = the 2nd candle may win it, <b>MTG2</b> = the 3rd candle (every earlier candle went the wrong way); all wrong = loss. "
        "Doji (open = close) or a missing candle is skipped: neither win nor loss and it does not break a loss run. "
        "<b>L</b> = longest run of back-to-back losses of that row, in time order (continues across days); the CSV says when it first happened. "
        "Green cell = win ratio 80%% or more, red cell = below 50%%. Rows with fewer than %d decided signals are left out of the PDF (they are in the CSV)." % minn, p9))
    story.append(Spacer(1, 4))

    # ---- overall
    story.append(Paragraph("Overall (all values together)", h2))
    allrows = []
    for key, lab in (("all_single", "ALL GREEN"), ("all_single", "ALL RED"), ("all_pair2", "2x GREEN"), ("all_pair2", "2x RED")):
        code = 1 if "GREEN" in lab else 0
        rec = res[key].get(code)
        if rec:
            allrows.append((data_row(lab, rec), rec))
    if allrows:
        story.append(table(allrows))
    else:
        story.append(Paragraph("No signals in this period.", p9))
    story.append(Paragraph("<i>ALL = every candle of that colour, whatever the value. 2x = two back-to-back candles with the same colour and the same value (the MT4 B2B reversal signal).</i>", p9))

    # ---- top
    tl = top_list(res)
    story.append(Paragraph("Best 25 slots  -  ranked by %s win ratio (decided signals >= %d)" % (MODE_EN[modes[-1]], minn), h2))
    if tl:
        head = ["#", "Slot", "Trade", "Signals"] + ["%s win" % MODE_EN[k] for k in modes] + ["L (%s)" % MODE_EN[modes[-1]], "Longest loss run first at"]
        rows = [head]
        st = [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
              ("FONTSIZE", (0, 0), (-1, -1), 7.4), ("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
              ("GRID", (0, 0), (-1, -1), 0.4, LINE), ("TOPPADDING", (0, 0), (-1, -1), 1.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.6)]
        for i, (p, dn, kind, code, sd, rec) in enumerate(tl):
            x = rec["m"][(sd, modes[-1])]
            side_dir = ("SELL" if code & 1 else "BUY") if sd == "rev" else ("BUY" if code & 1 else "SELL")
            r = [i + 1, _name(kind, code), "%s (%s)" % ("REVERSE" if sd == "rev" else "CONTINUE", side_dir), rec["n"]]
            for k in modes:
                pk, dk = wr(rec, sd, k)
                r.append("-" if pk is None else "%.1f%% (%d)" % (pk, dk))
            r += [x["b2b"], x["when"] or "-"]
            rows.append(r)
            st.append(("TEXTCOLOR", (1, i + 1), (1, i + 1), GREEN if code & 1 else RED))
            st.append(("FONTNAME", (1, i + 1), (1, i + 1), "Helvetica-Bold"))
            if i % 2 == 1:
                st.append(("BACKGROUND", (0, i + 1), (-1, i + 1), ZEBRA))
        cw = [24, 70, 100, 44] + [70] * nm + [62, 120]
        sc = (page[0] - 2 * M) / float(sum(cw))
        t = Table(rows, repeatRows=1, colWidths=[x * sc for x in cw])
        t.setStyle(TableStyle(st))
        story.append(t)
        story.append(Paragraph("<i>(number in brackets) = decided signals of that mode.</i>", p9))
    else:
        story.append(Paragraph("No row has %d or more decided signals - lower the minimum signals." % minn, p9))

    # ---- per colour / value tables
    for kind, ttl in (("single", "After ONE candle of that colour and value"), ("pair2", "After TWO back-to-back candles with the same colour and the same value")):
        for colr, lab, tc in ((1, "GREEN", GREEN), (0, "RED", RED)):
            data = []
            for code in sorted(c for c in res[kind] if (c & 1) == colr):
                rec = res[kind][code]
                if rec["n"] < minn:
                    continue
                data.append((data_row("%s %d" % (lab if kind == "single" else "2x" + lab, code >> 1), rec), rec))
            story.append(PageBreak())
            story.append(Paragraph("%s  -  %s" % (ttl, lab), h2))
            if data:
                story.append(table(data, tc))
            else:
                story.append(Paragraph("No value has %d or more signals." % minn, p9))

    bio = io.BytesIO()
    doc = SimpleDocTemplate(bio, pagesize=page, leftMargin=M, rightMargin=M, topMargin=M, bottomMargin=M,
                            title="%s M%d candle size report" % (res["pair"], res["tf"]))
    doc.build(story)
    bio.seek(0)
    return bio


# ====================================================================== Telegram text (Bengali)
def summary_text(res):
    modes = res["modes"]
    k = modes[-1]
    L = ["📊 %s • %d মিনিট • %s (%s → %s) • %d ট্রেডিং-দিন" % (pairs.pretty(res["pair"]), res["tf"], period_label(res["months"]), res["first"], res["last"], res["days"]),
         "📏 ইউনিট: %s (ইন্ডিকেটরের AutoUnit-এর মতো) • সিগন্যাল ক্যান্ডেল: %d • পরপর ২টা একই রঙ+মান: %d" % (fmt_unit(res["unit"]), res["n_single"], res["n_pair2"]), ""]
    for code, lab in ((1, "🟢 সব গ্রিন ক্যান্ডেলের পর"), (0, "🔴 সব রেড ক্যান্ডেলের পর")):
        rec = res["all_single"].get(code)
        if rec and rec["n"]:
            n = rec["n"]
            L.append("%s: রিভার্স %.0f%% • কন্টিনিউ %.0f%% • ডোজি %.0f%% (n=%d)" % (lab, 100.0 * rec["rev"] / n, 100.0 * rec["cont"] / n, 100.0 * rec["doji"] / n, n))
    for code, lab in ((1, "🟢🟢 পরপর ২টা একই গ্রিন+মান"), (0, "🔴🔴 পরপর ২টা একই রেড+মান")):
        rec = res["all_pair2"].get(code)
        if rec and rec["n"]:
            p, dn = wr(rec, "rev", k)
            L.append("%s: রিভার্স ট্রেড %s %s (n=%d)" % (lab, MODE_LB[k], "-" if p is None else "%.1f%%" % p, rec["n"]))
    tl = top_list(res, 8)
    L.append("")
    if tl:
        L.append("🏆 সেরা স্লট (%s উইন রেট, ন্যূনতম %d সিগন্যাল):" % (MODE_LB[k], res["minn"]))
        for p, dn, kind, code, sd, rec in tl:
            x = rec["m"][(sd, k)]
            L.append("%s %s → %s %.1f%% (n=%d, B2B লস %d)" % ("🟢" if code & 1 else "🔴", _name(kind, code), "রিভার্স" if sd == "rev" else "কন্টিনিউ", p, dn, x["b2b"]))
    else:
        L.append("ন্যূনতম %d সিগন্যালের মতো কোনো স্লট নেই — ন্যূনতম নমুনা কমাও বা সময়কাল বাড়াও।" % res["minn"])
    return "\n".join(L)


# ====================================================================== UI
def tick(on, label):
    return ("✅ " if on else "") + label


def text_main():
    ps = ", ".join(pairs.pretty(p) for p in S["pairs"]) or "— (বাছাই করোনি)"
    ms = " + ".join(MODE_LB[k] for k in sorted(S["mtg"]))
    t = ("🔢 ক্যান্ডেল সাইজ রিপোর্ট\n\n"
         "ইন্ডিকেটরের মতোই প্রতিটা ক্যান্ডেলের মান (বডি ÷ ইউনিট) ধরে দেখায়: গ্রিন/রেড ক্যান্ডেলে কোন মান আসার পর পরের ক্যান্ডেল রিভার্স করে, কোনটায় কন্টিনিউ করে — "
         "আর পরপর ২টা একই রঙ+একই মানের পরে কী হয়। নন-MTG / MTG উইন রেট আর ব্যাক-টু-ব্যাক লসসহ।\n\n"
         "⚙️ এখনকার সেটিং:\n• টাইম ফ্রেম: %d মিনিট\n• সময়কাল: %s\n• MTG: %s\n• আউটপুট: %s\n• ন্যূনতম নমুনা: %d সিগন্যাল\n• পেয়ার: %s\n\n"
         "পেয়ার বাছাই করে ▶️ চালাও চাপো। (/csreport USDJPY EURJPY লিখলে পেয়ার আগে থেকেই বাছা হবে)" % (
             S["tf"], period_label(S["months"]), ms, OUT_TX[S["out"]], S["minn"], ps))
    if S["mkt"] == "otc":
        t += "\n\n🧪 মার্কেট: OTC — পুরো ২৪ ঘণ্টা (০০:০০–২৩:৫৯); ডেটা OTC Neon ডাটাবেজ থেকে (একদিন আগের পর্যন্ত)।\nপেয়ার বাছাই করার আগে মার্কেট ঠিক আছে কি না দেখে নাও।"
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
        [Btn(tick(k in S["mtg"], MODE_LB[k]), callback_data="cs:mtg:%d" % k) for k in (0, 1, 2)],
        [Btn(tick(S["out"] == v, lb), callback_data="cs:out:" + v) for v, lb in OUT_LB.items()],
        [Btn(tick(S["minn"] == v, "n≥%d" % v), callback_data="cs:min:%d" % v) for v in MIN_PRESETS],
        [Btn("💱 পেয়ার (%d)" % len(S["pairs"]), callback_data="cs:pg:pairs")],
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
    try:
        async with D["lock"]:                     # same lock as the scans / engines (Render's small RAM)
            for i, pair in enumerate(st["pairs"]):
                await progress("⏳ ক্যান্ডেল সাইজ রিপোর্ট: %d/%d • %s" % (i + 1, len(st["pairs"]), pairs.pretty(pair)))
                now = int(time.time())
                ts, o, c = await asyncio.to_thread(source.load_oc, pair, now - (max(days, 7) + 3) * 86400, now + 86400)
                res = await asyncio.to_thread(analyze, pair, ts, o, c, st["tf"], st["months"], st["mtg"], st["minn"])
                if res is None or not res["n_single"]:
                    nodata.append(pairs.pretty(pair))
                    continue
                tag = "%s_M%d_%s" % (pair, st["tf"], stamp)
                head = "📊 %s • %d মিনিট • %s (%s → %s)" % (pairs.pretty(pair), st["tf"], period_label(st["months"]), res["first"], res["last"])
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
    if key == "run":
        if not S["pairs"]:
            return await q.answer("আগে অন্তত একটা পেয়ার বাছো", show_alert=True)
        if D["lock"].locked():
            return await q.answer("একটা স্ক্যান চলছে, শেষ হলে চাপো।", show_alert=True)
        await q.answer("শুরু হচ্ছে…")
        prog = await q.message.reply_text("⏳ ক্যান্ডেল সাইজ রিপোর্ট শুরু…")
        st = dict(S, pairs=list(S["pairs"]), mtg=sorted(S["mtg"]))
        ctx.application.bot_data["csreport_job"] = asyncio.create_task(job(q.message.chat_id, prog, st))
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
    elif key == "mtg":
        k = int(val)
        if k in S["mtg"]:
            if len(S["mtg"]) == 1:
                return await q.answer("অন্তত একটা মোড চালু থাকতে হবে", show_alert=True)
            S["mtg"] = [x for x in S["mtg"] if x != k]
        else:
            S["mtg"] = sorted(S["mtg"] + [k])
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
        await msg.reply_text("বুঝিনি। এভাবে লেখো: 7 / 7M / 45D / 1Y (১–%d দিনের মধ্যে)" % MAX_DAYS)
        raise ApplicationHandlerStop
    S["months"], S["wait"], S["page"] = months, False, "main"
    await show(msg)
    raise ApplicationHandlerStop


async def _clear_wait(update, ctx):
    """Another engine's command / button was used: forget a pending ✏️ prompt (does not stop the other handler)."""
    S["wait"] = False


def register(app, send, allowed, deny, lock, bot_getter):
    """Called once from bot.py main(): own command (/csreport), callbacks (cs:) and text handler — nothing existing is changed."""
    D.update(send=send, allowed=allowed, deny=deny, lock=lock, bot=bot_getter)
    app.add_handler(CommandHandler("csreport", cmd_csreport))
    app.add_handler(CallbackQueryHandler(on_cb, pattern=r"^cs:"))
    app.add_handler(CommandHandler(["engine3", "engine4", "engine6", "engine8", "engine9", "engine10", "engine11", "engine12", "engine13", "engine14", "engine15",
                                    "otctest", "realtest", "bugotcchecker", "mtgshift"], _clear_wait), group=-14)
    app.add_handler(CallbackQueryHandler(_clear_wait, pattern=r"^(e3|e4|e6|e8|e9|e10|e11|e12|e13|e14|e15|ot|rt|bo|ms):"), group=-14)
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text), group=-15)


COMMAND = BotCommand("csreport", "ক্যান্ডেল সাইজ রিপোর্ট: কোন মানের পর পরের ক্যান্ডেল রিভার্স/কন্টিনিউ (PDF/CSV)")
