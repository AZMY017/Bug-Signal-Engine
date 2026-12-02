"""Engine 15 — AUTO back-to-back loss (fully independent file: own state, own buttons e15:, own job; nothing imported from any other engine).\nThere is NO N to choose any more: every minute / colour / MTG uses its OWN N = its longest one-day back-to-back loss run (a minute whose longest run is 3 -> signal after exactly 3 losses; 4 -> after exactly 4; ...). Minutes with N below the chosen minimum (default 2, ✏️ custom) are skipped. The back-test and the replay therefore send each slot after ITS OWN number of losses. Only the chosen MTG levels are computed, loss streaks use numpy, and DB loads run ahead of the CPU part.\n\nEngine 12 text: automatic back-test + replay test in ONE command (own file; every other engine and /otctest stay untouched).

What it replaces by hand: /engine11 (build the 100%-win minute list) -> copy the list -> /otctest (paste it, pick a day, get the replay result).

How it works: you pick settings (time frame, period, MTG, back-to-back losses, minimum signals, pairs) and the TEST DAY(S) (yesterday / today /
typed dates, max 30). For every test day D the bot
  1. builds the radar list ONLY from candles before 00:00 of D (same code as /engine11 with 'custom date = D-1'), so D can never leak into its own list;
  2. replays that list on day D with the same code as /otctest (engine4.outcomes: N losses in a row -> next hour's trade is a SIGNAL, doji = win);
  3. sends (optional) the list of each day, (optional) every signal + result like live, the report with win ratio, the loss list and a CSV.
The embedded engine3/4/6/8/9 below are the same identical copies that /engine11 carries, so deleting radar11.py or otctest.py never breaks this file.
"""
import types


# ==========================================================================
# EMBEDDED COPY of engine3.py (identical code, private to this file)
# ==========================================================================
def _build_engine3():
    def _g():
        return _ns

    """Engine 3 — Minute Grid (pure numpy + reportlab, no Telegram, no database).

    Separate from engine.py / engine2.py (both untouched).

    What it does (one pair, one timeframe, last N days, chosen minute slots):
     * Candle colour per tf-candle: close > open = G, close < open = R, open == close = D (doji). Time = UTC+6 (BDT), hours 12..23.
     * For a chosen minute (e.g. :00) the entry candle is that minute of every hour (12:00, 13:00 ... 23:00) of every day.
       Win for a side (G = trade green, R = trade red):
         No-MTG : entry candle goes that way.
         MTG k  : entry goes that way (direct win), OR the entry and the next candles go the other way and candle k+1 (k = 1..3)
                  goes that way: MTG1 = 2nd candle wins, MTG2 = 3rd candle, MTG3 = 4th candle. All k+1 candles wrong = loss.
     * Doji is shown as D, is never a loss: an entry that is a doji, or an MTG step that lands on a doji / missing candle,
       is skipped (counted separately, neither win nor loss, does not break a loss streak).
     * Back-to-back loss = consecutive losses in hour order (12, 13 ... 23). Reported two ways:
       "day"   = streak restarts every day,   "chain" = streak continues from one day into the next.
    """
    import csv
    import datetime as dt
    import io

    import numpy as np

    OFF = 6 * 3600                 # UTC+6
    HOURS = list(range(12, 24))    # real market: entries 12:00 .. 23:59 BDT
    ALL_HOURS = list(range(24))    # OTC market: trades round the clock, entries 00:00 .. 23:59 BDT


    def hours_for(pair):
        """Entry hours (BDT) of a pair: real market 12..23, OTC pair (name ends with _otc) 0..23."""
        return ALL_HOURS if pair.endswith("_otc") else HOURS


    def hours_label(hours):
        return "%02d:00-23:59" % hours[0]
    PERIOD_DAYS = {1: 30, 2: 60, 3: 90, 6: 180, 12: 365}


    def period_days(months):
        """Days for a period given in months (any number, e.g. 4, 5 or 1.5 for 45 days)."""
        return PERIOD_DAYS.get(months) or max(1, int(round(months * 30)))


    def period_label_en(months):
        d = period_days(months)
        if d == 365:
            return "1 year"
        if d % 30 == 0 and d != 360:
            m = d // 30
            return "1 month" if m == 1 else "%d months" % m
        return "%d days" % d
    WD = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


    # ------------------------------------------------------------------ candles
    def to_tf(ts, o, c, tf):
        """M1 rows (ts unix sec, open, close) -> (local start seconds int64, direction int8) of tf-minute candles.
        A tf>1 candle needs all its tf one-minute candles (otherwise it is missing, never guessed)."""
        loc = np.asarray(ts, np.int64) + OFF
        o = np.asarray(o, np.float64)
        c = np.asarray(c, np.float64)
        if tf == 1:
            return loc - loc % 60, np.sign(c - o).astype(np.int8)
        b = loc // (60 * tf)
        chg = np.flatnonzero(np.diff(b)) + 1
        first = np.concatenate(([0], chg))
        last = np.concatenate((chg - 1, [len(b) - 1]))
        ok = ((last - first + 1) == tf) & ((loc[last] - loc[first]) == (tf - 1) * 60)
        first, last = first[ok], last[ok]
        return b[first] * 60 * tf, np.sign(c[last] - o[first]).astype(np.int8)


    def build_grid(lt, d, tf):
        """-> (first_day, dirm (D,S) int8, val (D,S) bool); S = candles per day. Day number = local day since epoch."""
        S = 1440 // tf
        day = lt // 86400
        d0 = int(day.min())
        nd = int(day.max()) - d0 + 1
        dirm = np.zeros((nd, S), np.int8)
        val = np.zeros((nd, S), bool)
        r = day - d0
        sl = (lt % 86400) // (60 * tf)
        dirm[r, sl] = d
        val[r, sl] = True
        return d0, dirm, val


    def pick_days(dirm, val, tf, months, hours=None):
        """Indices of the last N calendar days that have candles in the entry hours (the latest day is dropped if still running)."""
        HOURS = hours or _g()["HOURS"]
        per = 60 // tf
        win = val[:, HOURS[0] * per:(HOURS[-1] + 1) * per]
        has = win.any(1)
        if not has.any():
            return np.zeros(0, np.int64)
        last = int(np.flatnonzero(has)[-1])
        if not val[last, HOURS[-1] * per:(HOURS[-1] + 1) * per].any():     # hour 23 empty -> the day is not finished yet
            has[last] = False
            if not has.any():
                return np.zeros(0, np.int64)
            last = int(np.flatnonzero(has)[-1])
        first = max(0, last - period_days(months) + 1)
        idx = np.arange(first, last + 1)
        return idx[has[idx]]


    # ------------------------------------------------------------------ statistics
    def _fmt_run(d0, days, di0, h0, di1, h1):
        """Readable place of a loss streak: same day -> '2026-10-21 14h-19h', across days -> '2026-10-21 22h -> 2026-10-22 03h'."""
        a, b = day_date(d0, days[di0]).isoformat(), day_date(d0, days[di1]).isoformat()
        if di0 == di1:
            return "%s %02dh" % (a, h0) if h0 == h1 else "%s %02dh-%02dh" % (a, h0, h1)
        return "%s %02dh -> %s %02dh" % (a, h0, b, h1)


    def _streaks(out, days=None, d0=0, hours=None):
        """out (days, hours) int8: 1 win, -1 loss, 0 skipped (neither breaks nor extends a streak).
        -> (max streak inside a day, where, max streak chained over days, where). 'where' = first time it happened."""
        nd, k = out.shape
        H = hours or HOURS
        if days is None:
            days = np.arange(nd)
        best_d, where_d = 0, ""
        best_c, where_c = 0, ""
        cc, c_start = 0, None
        for i in range(nd):
            dc, d_start = 0, None
            for j in range(k):
                v = out[i, j]
                if v == -1:
                    if dc == 0:
                        d_start = j
                    dc += 1
                    if dc > best_d:
                        best_d, where_d = dc, _fmt_run(d0, days, i, H[d_start], i, H[j])
                    if cc == 0:
                        c_start = (i, j)
                    cc += 1
                    if cc > best_c:
                        best_c, where_c = cc, _fmt_run(d0, days, c_start[0], H[c_start[1]], i, H[j])
                elif v == 1:
                    dc = 0
                    cc = 0
        return best_d, where_d, best_c, where_c


    MAXK = 3
    MODES = ["No-MTG", "MTG1", "MTG2", "MTG3"]


    def _fast_streaks(out):
        """Same numbers as _streaks() (max loss run inside a day / chained over days; 0 = skipped never breaks a run),
        computed with numpy instead of a Python loop over every cell. No 'where' text."""
        nd, k = out.shape
        dc = np.zeros(nd, np.int32)
        best = np.zeros(nd, np.int32)
        for j in range(k):
            v = out[:, j]
            dc = np.where(v == -1, dc + 1, np.where(v == 1, 0, dc))
            np.maximum(best, dc, out=best)
        seq = out.reshape(-1)
        seq = seq[seq != 0]
        if seq.size == 0:
            return 0, 0
        wins = np.flatnonzero(seq == 1)
        edges = np.concatenate(([-1], wins, [seq.size]))
        return int(best.max()), int((np.diff(edges) - 1).max())


    def _pack(out, levels, skipped, days=None, d0=0, hours=None, fast=False):
        w = int((out == 1).sum())
        lo = int((out == -1).sum())
        n = w + lo
        if fast:
            bd, bc = _fast_streaks(out)
            wd = wc = ""
        else:
            bd, wd, bc, wc = _streaks(out, days, d0, hours)
        return dict(win=w, loss=lo, n=n, wr=(w / n if n else 0.0), levels=levels, skipped=skipped,
                    b2b_day=bd, b2b_day_at=wd, b2b_chain=bc, b2b_chain_at=wc)


    def minute_stats(dirm, val, tf, minute, days, d0=0, hours=None, ks=None, fast=False):
        """Statistics of the entry slot `minute` (0..59, multiple of tf) over the chosen days, for No-MTG and MTG1..MTG3.
        sides[G|R]['m'][k] = pack for MTG k (k = 0 means no MTG)."""
        per = 60 // tf
        S = 1440 // tf
        j = minute // tf
        HOURS = hours or _g()["HOURS"]
        fd = np.concatenate((dirm.reshape(-1), np.zeros(MAXK, np.int8))).astype(np.int8)
        fv = np.concatenate((val.reshape(-1), np.zeros(MAXK, bool)))
        idx = days[:, None] * S + np.array([h * per + j for h in HOURS])[None, :]
        e, ev = fd[idx], fv[idx]
        g = int((ev & (e == 1)).sum())
        r = int((ev & (e == -1)).sum())
        dj = int((ev & (e == 0)).sum())
        res = dict(minute=minute, days=len(days), g=g, r=r, doji=dj, sides={})
        for name, s in (("G", 1), ("R", -1)):
            direct = ev & (e == s)
            alive = ev & (e == -s)                 # entry wrong, still undecided
            win_lv = [direct]                      # win at level 0..k
            alive_after = [alive]                  # still wrong after step k  (-> loss for MTG k)
            skip_at = [np.zeros(e.shape, bool)]    # undecidable at step k (doji / missing candle)
            for step in range(1, (MAXK if ks is None else max(ks)) + 1):
                x, xv = fd[idx + step], fv[idx + step]
                win_lv.append(alive & xv & (x == s))
                skip_at.append(alive & ~(xv & (x != 0)))
                alive = alive & xv & (x == -s)
                alive_after.append(alive)
            modes = {}
            for k in (range(MAXK + 1) if ks is None else ks):
                wins = np.zeros(e.shape, bool)
                for lv in range(k + 1):
                    wins |= win_lv[lv]
                skipped = np.zeros(e.shape, bool)
                for st_ in range(1, k + 1):
                    skipped |= skip_at[st_]
                out = np.zeros(e.shape, np.int8)
                out[wins] = 1
                out[alive_after[k]] = -1
                modes[k] = _pack(out, [int(win_lv[lv].sum()) for lv in range(k + 1)], int(skipped.sum()), days, d0, HOURS, fast)
            res["sides"][name] = dict(m=modes)
        res["dominant"] = "G" if g >= r else "R"
        return res


    def analyze(pair, ts, o, c, tf, months, minutes, ks=None, fast=False):
        """-> dict with everything the PDF/CSV/text need, or None when there is not enough data."""
        if len(ts) < 500:
            return None
        lt, d = to_tf(ts, o, c, tf)
        if len(lt) == 0:
            return None
        d0, dirm, val = build_grid(lt, d, tf)
        hours = hours_for(pair)
        days = pick_days(dirm, val, tf, months, hours)
        if len(days) == 0:
            return None
        mins = sorted(minutes)
        return dict(pair=pair, tf=tf, months=months, d0=d0, dirm=dirm, val=val, days=days, minutes=mins, hours=hours,
                    stats=[minute_stats(dirm, val, tf, m, days, d0, hours, ks, fast) for m in mins])


    def day_date(d0, i):
        return dt.date(1970, 1, 1) + dt.timedelta(days=int(d0 + i))


    # ------------------------------------------------------------------ CSV
    def _letter(dv, vv):
        return ("G" if dv == 1 else "R" if dv == -1 else "D") if vv else ""


    def make_csv(res, kmax=MAXK):
        """-> (grid_csv bytes, summary_csv bytes). Grid: one row per day+hour, one column per minute slot."""
        tf, per = res["tf"], 60 // res["tf"]
        g = io.StringIO()
        w = csv.writer(g)
        w.writerow(["date", "weekday", "hour"] + ["%02d" % (k * tf) for k in range(per)])
        for i in res["days"]:
            dd = day_date(res["d0"], i)
            for h in res.get("hours", HOURS):
                w.writerow([dd.isoformat(), WD[dd.weekday()], "%02d" % h] +
                           [_letter(res["dirm"][i, h * per + k], res["val"][i, h * per + k]) for k in range(per)])
        s = io.StringIO()
        w = csv.writer(s)
        w.writerow(["pair", "tf_min", "minute", "days", "green", "red", "doji", "side", "mode", "win", "loss", "winrate_pct",
                    "win_direct", "win_mtg1", "win_mtg2", "win_mtg3", "step_skipped", "b2b_loss_day", "b2b_loss_day_when",
                    "b2b_loss_chain", "b2b_loss_chain_when"])
        for st in res["stats"]:
            for side in ("G", "R"):
                for k in range(kmax + 1):
                    x = st["sides"][side]["m"][k]
                    lv = x["levels"] + [""] * (MAXK + 1 - len(x["levels"]))
                    w.writerow([res["pair"], tf, "%02d" % st["minute"], st["days"], st["g"], st["r"], st["doji"],
                                "GREEN" if side == "G" else "RED", MODES[k], x["win"], x["loss"], "%.1f" % (100 * x["wr"]),
                                lv[0], lv[1], lv[2], lv[3], x["skipped"], x["b2b_day"], x["b2b_day_at"], x["b2b_chain"], x["b2b_chain_at"]])
        return g.getvalue().encode("utf-8-sig"), s.getvalue().encode("utf-8-sig")


    # ------------------------------------------------------------------ PDF
    def make_pdf(res, kmax=MAXK):
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4, landscape
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.platypus import Flowable, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

        tf, per = res["tf"], 60 // res["tf"]
        sel = set(m // tf for m in res["minutes"])
        pair = res["pair"].replace("_", "/")
        GREEN, RED, GREY = colors.Color(0.0, 0.5, 0.25), colors.Color(0.8, 0.15, 0.2), colors.Color(0.45, 0.45, 0.5)
        NAVY, LIGHT, ZEBRA = colors.Color(0.09, 0.22, 0.4), colors.Color(0.86, 0.91, 0.96), colors.Color(0.94, 0.96, 0.98)
        LINE = colors.Color(0.8, 0.84, 0.9)
        page = landscape(A4)
        M = 20
        width = page[0] - 2 * M
        HRS = res.get("hours", HOURS)

        class DayGrid(Flowable):
            RH, HH, TH, LW = 9.6, 10.5, 12.0, 26.0

            def __init__(self, i):
                super().__init__()
                self.i = i
                self.width = width
                self.height = self.TH + self.HH + len(HRS) * self.RH + 8

            def draw(self):
                cv = self.canv
                dd = day_date(res["d0"], self.i)
                cv.setFont("Helvetica-Bold", 8)
                cv.setFillColor(NAVY)
                cv.drawString(0, self.height - 9, "%s (%s)   %s   M%d   BDT UTC+6" % (dd.isoformat(), WD[dd.weekday()], pair, tf))
                cw = (self.width - self.LW) / per
                top = self.height - self.TH
                cv.setFillColor(NAVY)
                cv.rect(0, top - self.HH, self.width, self.HH, stroke=0, fill=1)
                cv.setFont("Helvetica-Bold", min(6.5, cw * 0.62))
                cv.setFillColor(colors.white)
                cv.drawCentredString(self.LW / 2, top - self.HH + 3, "H\\M")
                for k in range(per):
                    x = self.LW + k * cw
                    if k in sel:
                        cv.setFillColor(colors.Color(0.95, 0.6, 0.1))
                        cv.rect(x, top - self.HH, cw, self.HH, stroke=0, fill=1)
                        cv.setFillColor(colors.white)
                    cv.drawCentredString(x + cw / 2, top - self.HH + 3, "%02d" % (k * tf))
                fs = min(7.0, cw * 0.66)
                for r, h in enumerate(HRS):
                    y = top - self.HH - (r + 1) * self.RH
                    cv.setFillColor(LIGHT)
                    cv.rect(0, y, self.LW, self.RH, stroke=0, fill=1)
                    if r % 2 == 0:
                        cv.setFillColor(ZEBRA)
                        cv.rect(self.LW, y, self.width - self.LW, self.RH, stroke=0, fill=1)
                    for k in sel:
                        cv.setFillColor(colors.Color(1, 0.97, 0.8))
                        cv.rect(self.LW + k * cw, y, cw, self.RH, stroke=0, fill=1)
                    cv.setFillColor(NAVY)
                    cv.setFont("Helvetica-Bold", 7)
                    cv.drawCentredString(self.LW / 2, y + 2.4, "%02d" % h)
                    cv.setFont("Helvetica-Bold", fs)
                    for k in range(per):
                        n = h * per + k
                        if not res["val"][self.i, n]:
                            continue
                        v = res["dirm"][self.i, n]
                        cv.setFillColor(GREEN if v == 1 else RED if v == -1 else GREY)
                        cv.drawCentredString(self.LW + k * cw + cw / 2, y + 2.4, "G" if v == 1 else "R" if v == -1 else "D")

        h1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=15, textColor=NAVY, spaceAfter=4)
        h2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=10.5, textColor=NAVY, spaceBefore=6, spaceAfter=3)
        p9 = ParagraphStyle("p9", fontName="Helvetica", fontSize=8.5, leading=11)
        pc = ParagraphStyle("pc", fontName="Helvetica", fontSize=6.6, leading=7.8, alignment=0)

        def when(x, key):
            return Paragraph(x[key] or "-", pc)

        story = [Paragraph("%s  -  Engine 3 Minute Grid  (M%d)" % (pair, tf), h1)]
        dts = [day_date(res["d0"], i) for i in res["days"]]
        story.append(Paragraph(
            "Period: %s to %s  (%d trading days, last %s)   |   Entry hours %s BDT (UTC+6)   |   Entry minutes: %s" % (
                dts[0], dts[-1], len(dts), period_label_en(res["months"]), hours_label(HRS),
                ", ".join(":%02d" % m for m in res["minutes"])), p9))
        story.append(Paragraph(
            "<b>How to read:</b> GREEN block = you trade GREEN at that minute, RED block = you trade RED. The light-green block is the colour that appears more often at that minute. "
            "<b>No-MTG</b> win = the entry candle goes your way. <b>MTG1</b> = the 2nd candle may win it, <b>MTG2</b> = the 3rd candle, <b>MTG3</b> = the 4th candle "
            "(every earlier candle went the wrong way). Loss = all candles of that mode went the wrong way. "
            "Win breakdown = how many wins came directly, then from MTG step 1, 2, 3. "
            "Doji (open = close) is shown as D and is never a loss: a doji entry, or an MTG step landing on a doji, is skipped (not counted). "
            "B2B = longest run of back-to-back losses in hour order: day (restarts every day) / chain (continues across days); the two right columns say WHEN it first happened (BDT date and hour). "
            "Daily tables at the end: orange header = your selected minute(s).", p9))
        story.append(Spacer(1, 4))
        head = ["Trade", "Mode", "Win", "Win breakdown (direct + MTG steps)", "Loss", "WR %", "B2B\nday / chain",
                "Longest loss run - day (when)", "Longest loss run - chain (when)"]
        cw_ = [40, 46, 36, 150, 36, 40, 50, 204, 200]
        for st in res["stats"]:
            tot = st["g"] + st["r"]
            gp = 100.0 * st["g"] / tot if tot else 0.0
            rows = [head]
            style = [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                     ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, 0), 7),
                     ("FONTSIZE", (0, 1), (-1, -1), 7.6), ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                     ("ALIGN", (0, 0), (6, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                     ("GRID", (0, 0), (-1, -1), 0.4, LINE), ("TOPPADDING", (0, 1), (-1, -1), 1.5),
                     ("BOTTOMPADDING", (0, 1), (-1, -1), 1.5)]
            for side in ("G", "R"):
                r0 = len(rows)
                for k in range(kmax + 1):
                    x = st["sides"][side]["m"][k]
                    bd = " + ".join(str(v) for v in x["levels"][:kmax + 1])
                    rows.append(["GREEN" if side == "G" else "RED", MODES[k], x["win"], bd, x["loss"], "%.1f" % (100 * x["wr"]),
                                 "%d / %d" % (x["b2b_day"], x["b2b_chain"]), when(x, "b2b_day_at"), when(x, "b2b_chain_at")])
                    r = len(rows) - 1
                    style.append(("FONTNAME", (5, r), (5, r), "Helvetica-Bold"))
                    if side == st["dominant"]:
                        style.append(("BACKGROUND", (1, r), (-1, r), colors.Color(0.93, 0.97, 0.9)))
                    elif k % 2 == 1:
                        style.append(("BACKGROUND", (1, r), (-1, r), ZEBRA))
                style.append(("SPAN", (0, r0), (0, r0 + kmax)))
                style.append(("TEXTCOLOR", (0, r0), (0, r0), GREEN if side == "G" else RED))
                style.append(("FONTNAME", (0, r0), (0, r0), "Helvetica-Bold"))
                style.append(("LINEABOVE", (0, r0), (-1, r0), 0.9, NAVY))
            t = Table(rows, repeatRows=1, colWidths=cw_)
            t.setStyle(TableStyle(style))
            title = Paragraph("Minute :%02d   -   %d days   |   Green %d (%.0f%%)   Red %d (%.0f%%)   Doji %d" % (
                st["minute"], st["days"], st["g"], gp, st["r"], 100 - gp if tot else 0.0, st["doji"]), h2)
            story.append(KeepTogether([title, t]))
        story.append(PageBreak())
        story.append(Paragraph("Daily candle tables (G = green, R = red, D = doji)", h2))
        for i in res["days"]:
            story.append(KeepTogether([DayGrid(i)]))
        bio = io.BytesIO()
        doc = SimpleDocTemplate(bio, pagesize=page, leftMargin=M, rightMargin=M, topMargin=M, bottomMargin=M,
                                title="%s M%d minute grid" % (pair, tf))
        doc.build(story)
        bio.seek(0)
        return bio


    # ------------------------------------------------------------------ Telegram text (Bengali)
    def bn_text(res, limit=6):
        out = []
        for st in res["stats"][:limit]:
            tot = st["g"] + st["r"]
            gp = round(100 * st["g"] / tot) if tot else 0
            out.append(":%02d  (%d দিন • গ্রিন %d%% • রেড %d%% • ডোজি %d)" % (st["minute"], st["days"], gp, 100 - gp if tot else 0, st["doji"]))
            for side, icon, nm in (("G", "🟢", "গ্রিন"), ("R", "🔴", "রেড")):
                ms = st["sides"][side]["m"]
                star = " ⭐" if side == st["dominant"] else ""
                out.append("%s %s%s: " % (icon, nm, star) + " • ".join(
                    "%s %.0f%%" % (["নন-MTG", "MTG1", "MTG2", "MTG3"][k], 100 * ms[k]["wr"]) for k in range(MAXK + 1)))
                out.append("    B2B লস (দিনে/চেইন): " + " • ".join(
                    "%s %d/%d" % (["নন", "M1", "M2", "M3"][k], ms[k]["b2b_day"], ms[k]["b2b_chain"]) for k in range(MAXK + 1)))
                out.append("    📅 চেইন কবে: " + " • ".join(
                    "%s %s" % (["নন", "M1", "M2", "M3"][k], ms[k]["b2b_chain_at"] or "-") for k in range(MAXK + 1)))
            out.append("")
        if len(res["stats"]) > limit:
            out.append("… বাকি মিনিটগুলো PDF/CSV-তে।")
        return "\n".join(out)


    _ns = dict(locals())
    return types.SimpleNamespace(**{k: v for k, v in _ns.items() if not k.startswith("__")})


engine3 = _build_engine3()


# ==========================================================================
# EMBEDDED COPY of engine4.py (identical code, private to this file)
# ==========================================================================
def _build_engine4():
    def _g():
        return _ns

    """Engine 4 — Loss-Streak Signal Finder (pure numpy + reportlab, no Telegram, no database). engine.py / engine2.py / engine3.py are untouched.

    Question it answers (one pair, one timeframe, last N months, chosen minute slot, chosen colour):
      "Every hour 12:00..23:59 (UTC+6) I trade the same minute (e.g. :05) for GREEN (or RED). After N back-to-back losses,
       how many times did the NEXT trade come up in the period, and how many of those won / lost?"

    Rules (candle / MTG rules as Engine 3, but DOJI = WIN here):
     * Trade result per hour: win / loss. MTG k: entry goes your way = win; else the next candles may win (MTG1 = 2nd candle,
       MTG2 = 3rd, MTG3 = 4th); all k+1 candles wrong = loss.
     * DOJI (open == close) counts as a WIN (entry or any MTG step). The result tells how many of the wins were doji wins.
     * Only a missing candle (no data) gives no result: it is skipped and does not change the streak.
     * Streak = consecutive losses in hour order. scope "day": restarts every day. scope "chain": continues from one day into the next.
     * SIGNAL = the first trade after the streak reached N ("exact": streak == N; "atleast": every trade made while streak >= N).
       The signal trade is then a win (streak resets) or a loss (streak grows).
    """
    import csv
    import io

    import numpy as np

    e3 = engine3

    HOURS = e3.HOURS
    MAXK = e3.MAXK
    MODES = e3.MODES
    SIDE_NAME = {"G": "GREEN", "R": "RED"}


    def outcomes(dirm, val, tf, minute, days, side, k, hours=None):
        """-> (out (days,hours) int8: 1 win, -1 loss, 0 no data ; lvl int8: win level 0..k, -1 otherwise ; dj bool: the win came from a doji)."""
        per = 60 // tf
        S = 1440 // tf
        j = minute // tf
        s = 1 if side == "G" else -1
        HOURS = hours or _g()["HOURS"]
        fd = np.concatenate((dirm.reshape(-1), np.zeros(MAXK, np.int8))).astype(np.int8)
        fv = np.concatenate((val.reshape(-1), np.zeros(MAXK, bool)))
        idx = days[:, None] * S + np.array([h * per + j for h in HOURS])[None, :]
        e, ev = fd[idx], fv[idx]
        lvl = np.full(e.shape, -1, np.int8)
        lvl[ev & ((e == s) | (e == 0))] = 0
        dj = ev & (e == 0)
        alive = ev & (e == -s)
        for step in range(1, k + 1):
            x, xv = fd[idx + step], fv[idx + step]
            w = alive & xv & ((x == s) | (x == 0))
            dj |= w & (x == 0)
            lvl[w] = step
            alive = alive & xv & (x == -s)
        out = np.zeros(e.shape, np.int8)
        out[lvl >= 0] = 1
        out[alive] = -1
        return out, lvl, dj


    def find_signals(out, lvl, dj, n_loss, scope, atleast):
        """-> (list of (day_row, hour_col, result 1/-1, win_level, doji_win bool), missing_count). missing = no-data cells where a signal was due."""
        nd, nh = out.shape
        sigs, missing = [], 0
        streak = 0
        for i in range(nd):
            if scope == "day":
                streak = 0
            for j in range(nh):
                v = int(out[i, j])
                due = streak >= n_loss if atleast else streak == n_loss
                if v == 0:
                    if due:
                        missing += 1
                    continue
                if due:
                    sigs.append((i, j, v, int(lvl[i, j]), bool(dj[i, j])))
                streak = streak + 1 if v == -1 else 0
        return sigs, missing


    def analyze(pair, ts, o, c, tf, months, minutes, sides, k, n_loss, scope, atleast):
        """-> dict or None when there is not enough data."""
        if len(ts) < 500:
            return None
        lt, d = e3.to_tf(ts, o, c, tf)
        if len(lt) == 0:
            return None
        d0, dirm, val = e3.build_grid(lt, d, tf)
        hours = e3.hours_for(pair)
        days = e3.pick_days(dirm, val, tf, months, hours)
        if len(days) == 0:
            return None
        rows = []
        for m in sorted(minutes):
            for side in sides:
                out, lvl, dj = outcomes(dirm, val, tf, m, days, side, k, hours)
                bw, bl = int((out == 1).sum()), int((out == -1).sum())
                sigs, miss = find_signals(out, lvl, dj, n_loss, scope, atleast)
                sw = sum(1 for x in sigs if x[2] == 1)
                sl = len(sigs) - sw
                levels = [sum(1 for x in sigs if x[2] == 1 and x[3] == L) for L in range(k + 1)]
                rows.append(dict(minute=m, side=side, base_win=bw, base_loss=bl, base_dj=int((dj & (out == 1)).sum()),
                                 base_wr=(bw / (bw + bl) if bw + bl else 0.0),
                                 sig=len(sigs), win=sw, loss=sl, wr=(sw / len(sigs) if sigs else 0.0),
                                 doji_win=sum(1 for x in sigs if x[2] == 1 and x[4]), missing=miss, levels=levels,
                                 signals=[(int(days[i]), hours[j], v, L, d_) for i, j, v, L, d_ in sigs]))
        return dict(pair=pair, tf=tf, months=months, d0=d0, days=days, hours=hours, k=k, n_loss=n_loss, scope=scope, atleast=atleast, rows=rows)


    def _mode_text(res):
        return "%s | %d back-to-back loss (%s, %s)" % (MODES[res["k"]], res["n_loss"], "N or more" if res["atleast"] else "exactly N",
                                                      "day" if res["scope"] == "day" else "chain")


    # ------------------------------------------------------------------ CSV
    def make_csv(res):
        """-> (summary_csv bytes, signals_csv bytes)."""
        s = io.StringIO()
        w = csv.writer(s)
        w.writerow(["pair", "tf_min", "mtg", "b2b_loss_n", "rule", "minute", "side", "days", "signals", "win", "of_which_doji_win", "loss", "winrate_pct",
                    "win_direct", "win_mtg1", "win_mtg2", "win_mtg3", "no_data_skipped", "all_trades_win", "all_trades_loss", "all_trades_winrate_pct"])
        for r in res["rows"]:
            lv = r["levels"] + [""] * (MAXK + 1 - len(r["levels"]))
            w.writerow([res["pair"], res["tf"], MODES[res["k"]], res["n_loss"], ("atleast_" if res["atleast"] else "exact_") + res["scope"], "%02d" % r["minute"],
                        SIDE_NAME[r["side"]], len(res["days"]), r["sig"], r["win"], r["doji_win"], r["loss"], "%.1f" % (100 * r["wr"]),
                        lv[0], lv[1], lv[2], lv[3], r["missing"], r["base_win"], r["base_loss"], "%.1f" % (100 * r["base_wr"])])
        g = io.StringIO()
        w = csv.writer(g)
        w.writerow(["pair", "minute", "side", "date", "weekday", "hour", "result", "win_at", "doji_win"])
        for r in res["rows"]:
            for dayno, h, v, L, d_ in r["signals"]:
                dd = e3.day_date(res["d0"], dayno)
                w.writerow([res["pair"], "%02d" % r["minute"], SIDE_NAME[r["side"]], dd.isoformat(), e3.WD[dd.weekday()], "%02d" % h,
                            "WIN" if v == 1 else "LOSS", ("direct" if L == 0 else "MTG%d" % L) if v == 1 else "", "YES" if d_ else ""])
        return s.getvalue().encode("utf-8-sig"), g.getvalue().encode("utf-8-sig")


    # ------------------------------------------------------------------ PDF
    import os

    FONT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fonts", "FreeSans.ttf")   # GNU FreeSans (has Bengali)
    WD_BN = ["সোম", "মঙ্গল", "বুধ", "বৃহ", "শুক্র", "শনি", "রবি"]


    def bn_pdf_ok():
        """Bengali PDF needs the font file AND Pillow's text shaping (raqm) - reportlab alone cannot join Bengali letters."""
        try:
            from PIL import features
            return os.path.exists(FONT_PATH) and bool(features.check("raqm"))
        except Exception:  # noqa
            return False


    def make_pdf(res, lang="auto"):
        """lang 'bn' = Bengali text (rendered with shaping as images), 'en' = English, 'auto' = Bengali when possible."""
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4, landscape
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.platypus import Image as RLImage, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

        bn = bn_pdf_ok() if lang == "auto" else (lang == "bn" and bn_pdf_ok())
        res["pdf_lang"] = "bn" if bn else "en"
        SC = 4.0   # image pixels per point

        def rgb(c):
            return tuple(int(round(255 * v)) for v in (c.red, c.green, c.blue))

        def T(en, bnt, size=8, color=colors.black, bold=False, maxw=None, align="left"):
            """text cell/flowable: English string in English mode, shaped Bengali image in Bengali mode."""
            if not bn:
                return en
            from PIL import Image, ImageDraw, ImageFont
            f = ImageFont.truetype(FONT_PATH, int(size * SC), layout_engine=ImageFont.Layout.RAQM)
            lines, cur = [], ""
            for w_ in bnt.split(" "):
                t_ = (cur + " " + w_).strip()
                if maxw and cur and f.getlength(t_) > maxw * SC:
                    lines.append(cur)
                    cur = w_
                else:
                    cur = t_
            lines.append(cur)
            lead = int(size * SC * 1.55)
            wpx = max(int(f.getlength(x)) for x in lines) + 6
            hpx = lead * len(lines) + int(size * SC * 0.35)
            im = Image.new("RGBA", (wpx, hpx), rgb(color) + (0,))
            d = ImageDraw.Draw(im)
            for n, x in enumerate(lines):
                d.text((3, n * lead + int(size * SC * 0.2)), x, font=f, fill=rgb(color) + (255,), stroke_width=(1 if bold else 0), stroke_fill=rgb(color) + (255,))
            bio_ = io.BytesIO()
            im.save(bio_, "PNG")
            bio_.seek(0)
            img = RLImage(bio_, width=wpx / SC, height=hpx / SC)
            img.hAlign = "LEFT" if align == "left" else "CENTER"
            return img

        pair = res["pair"].replace("_", "/")
        GREEN, RED = colors.Color(0.0, 0.5, 0.25), colors.Color(0.8, 0.15, 0.2)
        NAVY, ZEBRA, LINE = colors.Color(0.09, 0.22, 0.4), colors.Color(0.94, 0.96, 0.98), colors.Color(0.8, 0.84, 0.9)
        page = landscape(A4)
        M = 24
        width = page[0] - 2 * M
        h1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=15, textColor=NAVY, spaceAfter=4)
        p9 = ParagraphStyle("p9", fontName="Helvetica", fontSize=8.5, leading=11)

        def flow(en, bnt, size=8.5, color=colors.black, bold=False, style=p9):
            if bn:
                return T(en, bnt, size, color, bold, maxw=width)
            return Paragraph(en, style)

        dts = [e3.day_date(res["d0"], i) for i in res["days"]]
        per_en = {1: "1 month", 2: "2 months", 3: "3 months", 6: "6 months", 12: "1 year"}[res["months"]]
        per_bn = {1: "১ মাস", 2: "২ মাস", 3: "৩ মাস", 6: "৬ মাস", 12: "১ বছর"}[res["months"]]
        mtg_bn = MODES[res["k"]].replace("No-MTG", "নন-MTG")
        rule_en = _mode_text(res)
        rule_bn = "%s | পরপর %d লস (%s, %s)" % (mtg_bn, res["n_loss"], "N বা বেশি" if res["atleast"] else "ঠিক N", "ডে" if res["scope"] == "day" else "চেইন")

        story = [flow("%s  -  Engine 4 Loss-Streak Signals  (M%d)" % (pair, res["tf"]),
                      "%s  -  ইঞ্জিন ৪: লসের পর সিগন্যাল  (M%d)" % (pair, res["tf"]), 15, NAVY, True, h1)]
        story.append(flow("Period: %s to %s (%d trading days, last %s)  |  Entry hours %s BDT (UTC+6)  |  %s" % (dts[0], dts[-1], len(dts), per_en, e3.hours_label(res["hours"]), rule_en),
                          "সময়কাল: %s থেকে %s (%d ট্রেডিং-দিন, শেষ %s)  |  ঘণ্টা %s (UTC+6)  |  %s" % (dts[0], dts[-1], len(dts), per_bn, e3.hours_label(res["hours"]), rule_bn), 8.5))
        story.append(Spacer(1, 3))
        story.append(flow(
            "<b>How to read:</b> every hour you trade the chosen minute (GREEN or RED). A <b>signal</b> is the trade that comes right after the chosen number of "
            "back-to-back losses. <b>Win breakdown</b> = wins that came directly, then from MTG step 1, 2, 3. "
            "<b>Doji rule:</b> a doji candle (open = close) is counted as a WIN (entry or MTG step); the column <b>Doji wins</b> says how many of the signal wins were doji wins. "
            "<b>No data</b> = a candle was missing, nothing counted. <b>All trades</b> = win rate of that same slot without any streak condition, for comparison.",
            "কীভাবে পড়বে: প্রতি ঘণ্টায় তুমি বাছা মিনিটে ট্রেড করো (গ্রিন বা রেড)। পরপর যতগুলো লস বেছেছ তার ঠিক পরের ট্রেডটাই সিগন্যাল। "
            "উইন ভাঙা = কয়টা উইন সরাসরি এসেছে, আর কয়টা MTG-র ১ম, ২য়, ৩য় ধাপে। "
            "ডোজির নিয়ম: ডোজি ক্যান্ডেল (ওপেন = ক্লোজ) উইন হিসেবে গোনা হয়েছে; 'তার মধ্যে ডোজি' কলামে দেখা যাবে সিগন্যালের উইনগুলোর মধ্যে কয়টা ডোজির কারণে উইন। "
            "ডেটা নেই = ক্যান্ডেল মিসিং, কিছু গোনা হয়নি। সব ট্রেডে উইন রেট = কোনো লস-শর্ত ছাড়া ওই একই স্লটের উইন রেট, তুলনার জন্য।", 8.5))
        story.append(Spacer(1, 5))
        story.append(flow("<b>Summary</b>", "সারসংক্ষেপ", 10.5, NAVY, True,
                          ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=10.5, textColor=NAVY, spaceAfter=3)))
        WH = colors.white
        head = [T("Minute", "মিনিট", 8, WH, True, align="c"), T("Trade", "ট্রেড", 8, WH, True, align="c"), T("Signals", "সিগন্যাল", 8, WH, True, align="c"),
                T("Win", "উইন", 8, WH, True, align="c"), T("of which doji", "তার মধ্যে ডোজি", 8, WH, True, align="c"), T("Loss", "লস", 8, WH, True, align="c"),
                T("WR %", "উইন রেট %", 8, WH, True, align="c"), T("Win breakdown", "উইন ভাঙা", 8, WH, True, align="c"),
                T("No data", "ডেটা নেই", 8, WH, True, align="c"), T("All trades WR %", "সব ট্রেডে উইন রেট %", 8, WH, True, align="c")]
        rows = [head]
        style = [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                 ("FONTSIZE", (0, 0), (-1, -1), 8), ("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                 ("GRID", (0, 0), (-1, -1), 0.4, LINE)]
        for r in res["rows"]:
            gcol = GREEN if r["side"] == "G" else RED
            rows.append([":%02d" % r["minute"],
                         T("GREEN" if r["side"] == "G" else "RED", "গ্রিন" if r["side"] == "G" else "রেড", 8, gcol, True, align="c"),
                         r["sig"], r["win"], r["doji_win"], r["loss"], "%.1f" % (100 * r["wr"]) if r["sig"] else "-",
                         " + ".join(str(v) for v in r["levels"]), r["missing"], "%.1f (%d/%d)" % (100 * r["base_wr"], r["base_win"], r["base_loss"])])
            i = len(rows) - 1
            if not bn:
                style.append(("TEXTCOLOR", (1, i), (1, i), gcol))
                style.append(("FONTNAME", (1, i), (1, i), "Helvetica-Bold"))
            if i % 2 == 0:
                style.append(("BACKGROUND", (0, i), (-1, i), ZEBRA))
        t = Table(rows, repeatRows=1, colWidths=[50, 55, 55, 45, 75, 45, 55, 110, 55, 115])
        t.setStyle(TableStyle(style))
        story.append(t)
        for r in res["rows"]:
            if not r["signals"]:
                continue
            story.append(PageBreak())
            side_en, side_bn = ("GREEN", "গ্রিন") if r["side"] == "G" else ("RED", "রেড")
            story.append(flow("<b>Signals - minute :%02d %s (%d signals: %d win, %d loss, %d of the wins are doji)</b>" % (r["minute"], side_en, r["sig"], r["win"], r["loss"], r["doji_win"]),
                              "সিগন্যালের তালিকা — মিনিট :%02d %s (%d সিগন্যাল: %d উইন, %d লস; উইনের মধ্যে %d টা ডোজি)" % (r["minute"], side_bn, r["sig"], r["win"], r["loss"], r["doji_win"]),
                              10.5, NAVY, True, ParagraphStyle("h2b", fontName="Helvetica-Bold", fontSize=10.5, textColor=NAVY, spaceAfter=4)))
            data = [["#", T("Date", "তারিখ", 7.6, WH, True, align="c"), T("Day", "বার", 7.6, WH, True, align="c"), T("Hour", "ঘণ্টা", 7.6, WH, True, align="c"),
                     T("Result", "ফলাফল", 7.6, WH, True, align="c"), T("Won at", "কোন ধাপে", 7.6, WH, True, align="c"), T("Doji win", "ডোজি উইন", 7.6, WH, True, align="c")]]
            st2 = [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                   ("FONTSIZE", (0, 0), (-1, -1), 7.6), ("ALIGN", (0, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("GRID", (0, 0), (-1, -1), 0.4, LINE),
                   ("TOPPADDING", (0, 0), (-1, -1), 1.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]
            for n, (dayno, h, v, L, d_) in enumerate(r["signals"], 1):
                dd = e3.day_date(res["d0"], dayno)
                col = GREEN if v == 1 else RED
                won_en = ("direct" if L == 0 else "MTG%d" % L) if v == 1 else "-"
                won_bn = ("সরাসরি" if L == 0 else "MTG%d" % L) if v == 1 else "-"
                data.append([n, dd.isoformat(), T(e3.WD[dd.weekday()], WD_BN[dd.weekday()], 7.6, align="c"), "%02d:%02d" % (h, r["minute"]),
                             T("WIN" if v == 1 else "LOSS", "উইন" if v == 1 else "লস", 7.6, col, True, align="c"), T(won_en, won_bn, 7.6, align="c"),
                             T("YES", "হ্যাঁ", 7.6, align="c") if d_ else ""])
                if not bn:
                    st2.append(("TEXTCOLOR", (4, n), (4, n), col))
                    st2.append(("FONTNAME", (4, n), (4, n), "Helvetica-Bold"))
                if n % 2 == 0:
                    st2.append(("BACKGROUND", (0, n), (-1, n), ZEBRA))
            t2 = Table(data, repeatRows=1, colWidths=[35, 80, 50, 60, 60, 70, 65])
            t2.setStyle(TableStyle(st2))
            story.append(t2)
        bio = io.BytesIO()
        SimpleDocTemplate(bio, pagesize=page, leftMargin=M, rightMargin=M, topMargin=M, bottomMargin=M,
                          title="%s M%d engine4" % (pair, res["tf"])).build(story)
        bio.seek(0)
        return bio


    # ------------------------------------------------------------------ Telegram text (Bengali)
    def bn_text(res, limit=24):
        k = res["k"]
        out = ["ℹ️ ডোজি = উইন হিসেবে গোনা হয়েছে।", ""]
        for r in res["rows"][:limit]:
            icon = "🟢" if r["side"] == "G" else "🔴"
            nm = "গ্রিন" if r["side"] == "G" else "রেড"
            out.append("%s :%02d %s" % (icon, r["minute"], nm))
            if r["sig"] == 0:
                out.append("   এই সময়ে কোনো সিগন্যাল আসেনি")
            else:
                out.append("   📡 সিগন্যাল %d • ✅ উইন %d • ❌ লস %d • উইন রেট %.0f%%" % (r["sig"], r["win"], r["loss"], 100 * r["wr"]))
                if k:
                    parts = ["ডাইরেক্ট %d" % r["levels"][0]] + ["MTG%d %d" % (L, r["levels"][L]) for L in range(1, k + 1)]
                    out.append("   উইন ভাঙা: " + " + ".join(parts))
                out.append("   🟰 %d টা উইনের মধ্যে %d টা ডোজি (ডোজিকে উইন ধরা হয়েছে)" % (r["win"], r["doji_win"]))
            if r["missing"]:
                out.append("   ➖ ক্যান্ডেল ডেটা নেই (স্কিপ): %d" % r["missing"])
            out.append("   তুলনা: এই স্লটের সব ট্রেডে উইন রেট %.0f%% (%d উইন / %d লস)" % (100 * r["base_wr"], r["base_win"], r["base_loss"]))
        if len(res["rows"]) > limit:
            out.append("… বাকিগুলো PDF/CSV-তে।")
        return "\n".join(out)


    _ns = dict(locals())
    return types.SimpleNamespace(**{k: v for k, v in _ns.items() if not k.startswith("__")})


engine4 = _build_engine4()


# ==========================================================================
# EMBEDDED COPY of engine6.py (identical code, private to this file)
# ==========================================================================
def _build_engine6():
    def _g():
        return _ns

    """Engine 6 — Minute Grid, ranked by back-to-back loss (pure numpy + reportlab, no Telegram, no database).

    engine.py .. engine4.py are untouched. Engine 6 runs exactly like Engine 3 (same data, same candle / MTG / doji rules,
    same pair + minute selection, same B2B day / chain numbers: engine3.analyze is reused 1:1). Only the PDF / CSV layout is new:

     * Engine 3 lists the minutes in time order (:00, :01, :02 ...). Engine 6 does NOT.
     * Charts come in this order:  No-MTG  ->  MTG1  ->  MTG2  ->  MTG3  (only up to the MTG step you choose).
     * Inside every mode there are TWO separate charts: first GREEN (you trade green), then RED (you trade red).
     * In every chart the chosen minutes are sorted by the SMALLEST back-to-back loss inside ONE DAY first
       (sort: B2B day, then B2B chain, then higher win rate, then earlier minute). Rank 1 = the safest minute.
     * Above each chart one line says which minutes have the lowest B2B-day loss.
     * The daily G/R candle tables of Engine 3 are kept at the end (orange header = your selected minute).
    """
    import csv
    import io

    e3 = engine3

    MAXK = e3.MAXK
    MODES = e3.MODES
    WD = e3.WD
    HOURS = e3.HOURS
    SIDE = {"G": "GREEN", "R": "RED"}


    def analyze(pair, ts, o, c, tf, months, minutes, ks=None, fast=False):
        """Same as Engine 3."""
        return e3.analyze(pair, ts, o, c, tf, months, minutes, ks, fast)


    def ranked(res, k, side):
        """-> list of row dicts for MTG level k and one side ('G' or 'R'), smallest one-day B2B loss first."""
        rows = []
        for st in res["stats"]:
            x = st["sides"][side]["m"][k]
            rows.append(dict(minute=st["minute"], side=side, g=st["g"], r=st["r"], doji=st["doji"], days=st["days"],
                             win=x["win"], loss=x["loss"], wr=x["wr"], n=x["n"], levels=x["levels"], skipped=x["skipped"],
                             b2b_day=x["b2b_day"], b2b_chain=x["b2b_chain"], day_at=x["b2b_day_at"], chain_at=x["b2b_chain_at"]))
        rows.sort(key=lambda r: (r["b2b_day"], r["b2b_chain"], -r["wr"], r["minute"]))
        for i, r in enumerate(rows):
            r["rank"] = i + 1
        return rows


    def best_line(rows, limit=12):
        """'Lowest B2B (one day) = 2  ->  :05 :12 :30' for the minutes that share the smallest value."""
        if not rows:
            return "-"
        lo = rows[0]["b2b_day"]
        ms = [r["minute"] for r in rows if r["b2b_day"] == lo]
        txt = " ".join(":%02d" % m for m in ms[:limit])
        if len(ms) > limit:
            txt += " ... (+%d)" % (len(ms) - limit)
        return "Lowest B2B loss in one day = %d  ->  minutes: %s" % (lo, txt)


    # ------------------------------------------------------------------ CSV
    def make_csv(res, levels=None):
        """-> (grid_csv bytes, ranked_summary_csv bytes). Grid is the same as Engine 3; the summary is ranked."""
        levels = sorted(set(range(MAXK + 1) if levels is None else levels))
        grid, _ = e3.make_csv(res, max(levels))
        s = io.StringIO()
        w = csv.writer(s)
        w.writerow(["pair", "tf_min", "mode", "trade", "rank", "minute", "days", "green", "red", "doji", "win", "loss",
                    "winrate_pct", "win_direct", "win_mtg1", "win_mtg2", "win_mtg3", "step_skipped", "b2b_loss_day",
                    "b2b_loss_chain", "b2b_loss_day_when", "b2b_loss_chain_when"])
        for k in levels:
            for side in ("G", "R"):
                for r in ranked(res, k, side):
                    lv = r["levels"] + [""] * (MAXK + 1 - len(r["levels"]))
                    w.writerow([res["pair"], res["tf"], MODES[k], SIDE[side], r["rank"], "%02d" % r["minute"], r["days"],
                                r["g"], r["r"], r["doji"], r["win"], r["loss"], "%.1f" % (100 * r["wr"]),
                                lv[0], lv[1], lv[2], lv[3], r["skipped"], r["b2b_day"], r["b2b_chain"],
                                r["day_at"], r["chain_at"]])
        return grid, s.getvalue().encode("utf-8-sig")


    # ------------------------------------------------------------------ PDF
    def make_pdf(res, levels=None):
        levels = sorted(set(range(MAXK + 1) if levels is None else levels))
        from reportlab.lib import colors
        from reportlab.lib.pagesizes import A4, landscape
        from reportlab.lib.styles import ParagraphStyle
        from reportlab.platypus import Flowable, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

        tf, per = res["tf"], 60 // res["tf"]
        sel = set(m // tf for m in res["minutes"])
        HRS = res.get("hours", HOURS)
        pair = res["pair"].replace("_", "/")
        GREEN, RED = colors.Color(0.0, 0.5, 0.25), colors.Color(0.8, 0.15, 0.2)
        NAVY, LIGHT, ZEBRA = colors.Color(0.09, 0.22, 0.4), colors.Color(0.86, 0.91, 0.96), colors.Color(0.94, 0.96, 0.98)
        LINE, GOLD, GREY = colors.Color(0.8, 0.84, 0.9), colors.Color(1.0, 0.96, 0.78), colors.Color(0.45, 0.45, 0.5)
        page = landscape(A4)
        M = 20
        width = page[0] - 2 * M

        def b2b_bg(v):
            if v <= 2:
                return colors.Color(0.80, 0.93, 0.80)
            if v == 3:
                return colors.Color(0.90, 0.96, 0.78)
            if v == 4:
                return colors.Color(1.0, 0.95, 0.70)
            if v == 5:
                return colors.Color(1.0, 0.85, 0.65)
            return colors.Color(0.98, 0.72, 0.72)

        class DayGrid(Flowable):
            RH, HH, TH, LW = 9.6, 10.5, 12.0, 26.0

            def __init__(self, i):
                super().__init__()
                self.i = i
                self.width = width
                self.height = self.TH + self.HH + len(HRS) * self.RH + 8

            def draw(self):
                cv = self.canv
                dd = e3.day_date(res["d0"], self.i)
                cv.setFont("Helvetica-Bold", 8)
                cv.setFillColor(NAVY)
                cv.drawString(0, self.height - 9, "%s (%s)   %s   M%d   BDT UTC+6" % (dd.isoformat(), WD[dd.weekday()], pair, tf))
                cw = (self.width - self.LW) / per
                top = self.height - self.TH
                cv.setFillColor(NAVY)
                cv.rect(0, top - self.HH, self.width, self.HH, stroke=0, fill=1)
                cv.setFont("Helvetica-Bold", min(6.5, cw * 0.62))
                cv.setFillColor(colors.white)
                cv.drawCentredString(self.LW / 2, top - self.HH + 3, "H\\M")
                for k in range(per):
                    x = self.LW + k * cw
                    if k in sel:
                        cv.setFillColor(colors.Color(0.95, 0.6, 0.1))
                        cv.rect(x, top - self.HH, cw, self.HH, stroke=0, fill=1)
                        cv.setFillColor(colors.white)
                    cv.drawCentredString(x + cw / 2, top - self.HH + 3, "%02d" % (k * tf))
                fs = min(7.0, cw * 0.66)
                for r, h in enumerate(HRS):
                    y = top - self.HH - (r + 1) * self.RH
                    cv.setFillColor(LIGHT)
                    cv.rect(0, y, self.LW, self.RH, stroke=0, fill=1)
                    if r % 2 == 0:
                        cv.setFillColor(ZEBRA)
                        cv.rect(self.LW, y, self.width - self.LW, self.RH, stroke=0, fill=1)
                    for k in sel:
                        cv.setFillColor(colors.Color(1, 0.97, 0.8))
                        cv.rect(self.LW + k * cw, y, cw, self.RH, stroke=0, fill=1)
                    cv.setFillColor(NAVY)
                    cv.setFont("Helvetica-Bold", 7)
                    cv.drawCentredString(self.LW / 2, y + 2.4, "%02d" % h)
                    cv.setFont("Helvetica-Bold", fs)
                    for k in range(per):
                        n = h * per + k
                        if not res["val"][self.i, n]:
                            continue
                        v = res["dirm"][self.i, n]
                        cv.setFillColor(GREEN if v == 1 else RED if v == -1 else GREY)
                        cv.drawCentredString(self.LW + k * cw + cw / 2, y + 2.4, "G" if v == 1 else "R" if v == -1 else "D")

        h1 = ParagraphStyle("h1", fontName="Helvetica-Bold", fontSize=15, textColor=NAVY, spaceAfter=4)
        h2 = ParagraphStyle("h2", fontName="Helvetica-Bold", fontSize=12, textColor=NAVY, spaceBefore=4, spaceAfter=3)
        hg = ParagraphStyle("hg", fontName="Helvetica-Bold", fontSize=11, textColor=GREEN, spaceBefore=6, spaceAfter=2)
        hr = ParagraphStyle("hr", fontName="Helvetica-Bold", fontSize=11, textColor=RED, spaceBefore=6, spaceAfter=2)
        p9 = ParagraphStyle("p9", fontName="Helvetica", fontSize=8.5, leading=11)
        pb = ParagraphStyle("pb", fontName="Helvetica-Bold", fontSize=8.5, leading=11, textColor=NAVY, spaceAfter=3)
        pc = ParagraphStyle("pc", fontName="Helvetica", fontSize=6.6, leading=7.8)

        dts = [e3.day_date(res["d0"], i) for i in res["days"]]
        story = [Paragraph("%s  -  Engine 6 Ranked Minute Charts  (M%d)" % (pair, tf), h1)]
        story.append(Paragraph(
            "Period: %s to %s  (%d trading days, last %s)   |   Entry hours %s BDT (UTC+6)   |   Entry minutes: %s" % (
                dts[0], dts[-1], len(dts), e3.period_label_en(res["months"]), e3.hours_label(HRS),
                ", ".join(":%02d" % m for m in res["minutes"])), p9))
        story.append(Paragraph(
            "<b>How to read:</b> the charts follow this order: <b>No-MTG</b>, then <b>MTG1</b>, <b>MTG2</b>, <b>MTG3</b> (up to the step you chose). "
            "Every mode has a <b>GREEN chart</b> (you trade green at that minute every hour) and then a <b>RED chart</b> (you trade red). "
            "Inside a chart the minutes are NOT in time order: they are <b>ranked by the smallest back-to-back (B2B) loss inside one day first</b> "
            "(then B2B chain, then higher win rate). Rank 1 = the safest minute. "
            "<b>MTG1</b> = the 2nd candle may win, <b>MTG2</b> = the 3rd, <b>MTG3</b> = the 4th (every earlier candle went the wrong way). "
            "Doji is never a loss (skipped). B2B = longest run of consecutive losses in hour order: day (restarts every day) / chain (continues across days). "
            "B2B colour: green 0-2, light green 3, yellow 4, orange 5, red 6+. Daily candle tables at the end: orange header = your selected minute(s).", p9))

        head = ["Rank", "Minute", "Win", "Loss", "WR %", "B2B day", "B2B chain", "Win breakdown (direct + MTG steps)",
                "Longest loss run - day (when)", "Longest loss run - chain (when)"]
        cw = [32, 40, 38, 38, 40, 44, 46, 130, 200, 214]

        def chart(k, side):
            rows = ranked(res, k, side)
            data = [head]
            style = [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                     ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, 0), 7.2),
                     ("FONTSIZE", (0, 1), (-1, -1), 7.8), ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                     ("ALIGN", (0, 0), (7, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                     ("GRID", (0, 0), (-1, -1), 0.4, LINE), ("TOPPADDING", (0, 1), (-1, -1), 1.6),
                     ("BOTTOMPADDING", (0, 1), (-1, -1), 1.6)]
            for i, r in enumerate(rows, start=1):
                bd = " + ".join(str(v) for v in r["levels"][:k + 1])
                data.append([r["rank"], ":%02d" % r["minute"], r["win"], r["loss"], "%.1f" % (100 * r["wr"]),
                             r["b2b_day"], r["b2b_chain"], bd, Paragraph(r["day_at"] or "-", pc), Paragraph(r["chain_at"] or "-", pc)])
                if r["rank"] <= 3:
                    style.append(("BACKGROUND", (0, i), (1, i), GOLD))
                elif i % 2 == 0:
                    style.append(("BACKGROUND", (0, i), (1, i), ZEBRA))
                style.append(("FONTNAME", (1, i), (1, i), "Helvetica-Bold"))
                style.append(("FONTNAME", (4, i), (4, i), "Helvetica-Bold"))
                style.append(("BACKGROUND", (5, i), (5, i), b2b_bg(r["b2b_day"])))
                style.append(("BACKGROUND", (6, i), (6, i), b2b_bg(r["b2b_chain"])))
            t = Table(data, repeatRows=1, colWidths=cw)
            t.setStyle(TableStyle(style))
            title = Paragraph("%s  -  %s" % (MODES[k], "GREEN chart (trade green)" if side == "G" else "RED chart (trade red)"),
                              hg if side == "G" else hr)
            return [KeepTogether([title, Paragraph(best_line(rows), pb)]), t]

        for k in levels:
            story.append(PageBreak())
            story.append(Paragraph("%s  -  %s  -  ranked by smallest back-to-back loss in one day" % (pair, MODES[k]), h2))
            story.extend(chart(k, "G"))
            story.append(Spacer(1, 8))
            story.extend(chart(k, "R"))

        story.append(PageBreak())
        story.append(Paragraph("Daily candle tables (G = green, R = red, D = doji)", h2))
        for i in res["days"]:
            story.append(KeepTogether([DayGrid(i)]))
        bio = io.BytesIO()
        doc = SimpleDocTemplate(bio, pagesize=page, leftMargin=M, rightMargin=M, topMargin=M, bottomMargin=M,
                                title="%s M%d ranked minute charts" % (pair, tf))
        doc.build(story)
        bio.seek(0)
        return bio


    _ns = dict(locals())
    return types.SimpleNamespace(**{k: v for k, v in _ns.items() if not k.startswith("__")})


engine6 = _build_engine6()


# ==========================================================================
# EMBEDDED COPY of engine8.py (identical code, private to this file)
# ==========================================================================
def _build_engine8():
    def _g():
        return _ns

    """Engine 8 — Engine 6's numbers, but sent as plain Telegram TEXT (no PDF, no buttons, no database, no Telegram code here).

    Engine 8 reuses engine6 / engine3 1:1 (same data, same candle / MTG / doji rules, same B2B day / chain numbers, same ranking).
    Only the output differs: for every pair / MTG step we return one short text with two headings, GREEN and RED, and under each
    heading the minutes that share the LOWEST one-day back-to-back loss.
    """
    pass  # engine6 is embedded below

    MAXK = engine6.MAXK
    MODES = engine6.MODES
    LIMIT = 4000        # Telegram's hard limit is 4096 characters per message


    def analyze(pair, ts, o, c, tf, months, minutes):
        """Same as Engine 6 / Engine 3."""
        return engine6.analyze(pair, ts, o, c, tf, months, minutes)


    def collect(res, levels):
        """-> {k: {'G': ranked rows, 'R': ranked rows}} for every chosen MTG level (rows already sorted, rank 1 first)."""
        return {k: {s: engine6.ranked(res, k, s) for s in ("G", "R")} for k in sorted(set(levels))}


    def lowest(rows):
        """-> (lowest one-day B2B loss, [minutes that have it, in rank order]); (None, []) when there are no rows."""
        if not rows:
            return None, []
        lo = rows[0]["b2b_day"]          # rows are sorted by b2b_day first
        return lo, [r["minute"] for r in rows if r["b2b_day"] == lo]


    def minutes_line(rows):
        """-> (lowest one-day B2B loss, ':05 :12 :30') for the minutes that share it, sorted by time; (None, '—') when no data."""
        lo, mins = lowest(rows)
        if lo is None:
            return None, "—"
        return lo, " ".join(":%02d" % m for m in sorted(mins))


    def side_block(icon, name, rows):
        lo, line = minutes_line(rows)
        title = "%s %s" % (icon, name) if lo is None else "%s %s • B2B ডে লস: %d" % (icon, name, lo)
        return "%s\n%s" % (title, line)


    def messages(head, rows_by_k, labels):
        """-> list of message texts (each <= LIMIT chars) for one pair.

        head: first line (pair / time frame / period); rows_by_k: collect() output; labels: {k: 'MTG1', ...}.
        """
        blocks = []
        for k in sorted(rows_by_k):
            d = rows_by_k[k]
            blocks.append("%s\n\n%s\n\n%s" % (labels.get(k, MODES[k]), side_block("🟢", "গ্রিন", d["G"]), side_block("🔴", "রেড", d["R"])))
        out, cur = [], head
        for b in blocks:
            nxt = cur + "\n\n━━━━━━━━━━\n" + b
            if len(nxt) > LIMIT and cur != head:
                out.append(cur)
                cur = head + "\n\n━━━━━━━━━━\n" + b
            else:
                cur = nxt
        out.append(cur)
        return [t[:LIMIT] for t in out]


    _ns = dict(locals())
    return types.SimpleNamespace(**{k: v for k, v in _ns.items() if not k.startswith("__")})


engine8 = _build_engine8()


# ==========================================================================
# EMBEDDED COPY of engine9.py (identical code, private to this file)
# ==========================================================================
def _build_engine9():
    def _g():
        return _ns

    """Engine 9 — Engine 8 + Engine 4 in one step (no database, no Telegram code here).

    1) Engine 8 part: for every pair, find the minutes that share the LOWEST one-day back-to-back loss at the chosen MTG,
       separately for GREEN and for RED (same data / candle / MTG / doji rules as Engine 3 / 6 / 8).
    2) Engine 4 part: take exactly those minutes (GREEN minutes -> GREEN trades, RED minutes -> RED trades) and run the
       "signal after N back-to-back losses" counting of Engine 4 on them (doji = win, same as Engine 4).
    Output is a short Telegram text: per side and per minute -> signals, win, loss, win rate, doji wins, plus a total line.
    """
    e3 = engine3
    pass  # engine4 is embedded below
    pass  # engine6 is embedded below
    pass  # engine8 is embedded below

    MODES = engine6.MODES
    HOURS = e3.HOURS
    LIMIT = 4000        # Telegram's hard limit is 4096 characters per message


    def analyze(pair, ts, o, c, tf, months, ks, n_loss, scope, atleast):
        """ks = list of MTG levels (0..3). -> dict or None when there is not enough data."""
        ks = sorted(set(ks))
        res = engine6.analyze(pair, ts, o, c, tf, months, list(range(0, 60, tf)), ks, True)
        if res is None:
            return None
        coll = engine8.collect(res, ks)
        per = {}
        for k in ks:
            sides = {}
            for side in ("G", "R"):
                # CHANGED vs Engine 14 (was engine8.lowest = only the minutes with the LOWEST B2B): take every minute whose longest loss run
                # (day or chain, same as the chosen scope) is exactly N, because only those minutes reach N losses in a row and then win.
                key = "b2b_day" if scope == "day" else "b2b_chain"
                mins = [r["minute"] for r in coll[k][side] if r[key] == n_loss]
                lo = n_loss if mins else None
                rows = []
                for m in sorted(mins):
                    out, lvl, dj = engine4.outcomes(res["dirm"], res["val"], tf, m, res["days"], side, k, res["hours"])
                    sigs, miss = engine4.find_signals(out, lvl, dj, n_loss, scope, atleast)
                    sw = sum(1 for x in sigs if x[2] == 1)
                    rows.append(dict(minute=m, sig=len(sigs), win=sw, loss=len(sigs) - sw,
                                     doji=sum(1 for x in sigs if x[2] == 1 and x[4]), missing=miss, signals=sigs))
                sides[side] = dict(lo=lo, rows=rows)
            per[k] = sides
        return dict(pair=pair, tf=tf, months=months, d0=res["d0"], days=res["days"], hours=res["hours"], ks=ks, n_loss=n_loss,
                    scope=scope, atleast=atleast, per=per)


    def _wr(w, n):
        return "%.0f%%" % (100.0 * w / n) if n else "-"


    def side_block(icon, name, d):
        if d["lo"] is None or not d["rows"]:
            return "%s %s\nডেটা নেই" % (icon, name)
        lines = ["%s %s • B2B ডে লস: %d" % (icon, name, d["lo"])]
        for r in d["rows"]:
            if r["sig"] == 0:
                lines.append(":%02d → 📡0" % r["minute"])
            else:
                lines.append(":%02d → 📡%d ✅%d ❌%d • %s • ডোজি %d" % (
                    r["minute"], r["sig"], r["win"], r["loss"], _wr(r["win"], r["sig"]), r["doji"]))
        sig = sum(r["sig"] for r in d["rows"])
        win = sum(r["win"] for r in d["rows"])
        loss = sum(r["loss"] for r in d["rows"])
        dj = sum(r["doji"] for r in d["rows"])
        lines.append("মোট → 📡%d ✅%d ❌%d • %s • ডোজি %d" % (sig, win, loss, _wr(win, sig), dj))
        return "\n".join(lines)


    def messages(head, res, labels, scope_txt):
        """-> list of message texts (each <= LIMIT chars) for one pair (one block per chosen MTG level)."""
        top = "%s\nপরপর %d লস (%s, %s) • ডোজি = উইন" % (
            head, res["n_loss"], "N বা বেশি" if res["atleast"] else "ঠিক N", scope_txt)
        blocks = []
        for k in res["ks"]:
            d = res["per"][k]
            blocks.append("%s\n\n%s\n\n%s" % (labels.get(k, MODES[k]), side_block("🟢", "গ্রিন", d["G"]), side_block("🔴", "রেড", d["R"])))
        out, cur = [], top
        for b in blocks:
            nxt = cur + "\n\n━━━━━━━━━━\n" + b
            if len(nxt) > LIMIT and cur != top:
                out.append(cur)
                cur = top + "\n\n━━━━━━━━━━\n" + b
            else:
                cur = nxt
        out.append(cur)
        return [t[:LIMIT] for t in out]


    _ns = dict(locals())
    return types.SimpleNamespace(**{k: v for k, v in _ns.items() if not k.startswith("__")})


engine9 = _build_engine9()




# ==========================================================================
# ENGINE 12 — own code starts here (everything above is the embedded engine3/4/6/8/9, unchanged)
# ==========================================================================
import asyncio
import csv
import datetime as dt
import html
import io
import logging
import re
import time

import numpy as np
from telegram import BotCommand, InlineKeyboardButton as Btn, InlineKeyboardMarkup as Markup
from telegram.error import BadRequest
from telegram.ext import ApplicationHandlerStop, CallbackQueryHandler, CommandHandler, MessageHandler, filters

import pairs
import tidy
import source

log = logging.getLogger("engine15")
BDT = pairs.BDT
OFF = engine3.OFF
SHOW_SHORT_WARN = False             # Engine 15: no '⚠️ X: N দিনের ডেটা চেয়েছিলে, ডাটাবেজে পেয়েছি ...' lines (set True to bring them back)
MAX_DAYS = 30                      # most test days in one run
E3_MAX_DAYS = 365
WAIT_SECS = 900                    # a ✏️ prompt that nobody answers expires after 15 minutes
UP, DOWN = "UP (Call) 📈", "DOWN (Put) 📉"
SUP = {1: "¹", 2: "²", 3: "³"}
MTG_LB = {0: "নন-MTG", 1: "MTG1", 2: "MTG2", 3: "MTG3"}
MINN_PRESETS = (2, 3, 4)
TF_PRESETS = (1, 3, 5)
MONTH_PRESETS = (3, 5, 6)
MINSIG_PRESETS = (1, 3, 5)
D = {}                             # injected by register(): send, allowed, deny, lock, bot

# wait: False | "tf" | "months" | "minsig" | "nloss" | "dates" | "wlb" | "wpct"
# days: "y" (yesterday) | "t" (today) | "custom" (E["dates"] = list of ISO dates)
WO_MODES = {"white": ("⚪", "WHITEOUT", "হোয়াইট আউট"), "black": ("⚫", "BLACKOUT", "ব্ল্যাক আউট")}   # Blackout = the opposite colour of the Reference wins
WO_LB_PRESETS = (7, 8, 10)         # ⚪ WHITEOUT mode: lookback days
WO_PCT_PRESETS = (100, 80, 60)     # ⚪ WHITEOUT mode: confirmation %
WO_MIN_VALID_PCT = 60              # a slot needs at least this % of the lookback days to have valid candles (same as the OTC signal bot)
E = dict(mkt="real", tf=1, months=4, mtg=[1], minn=2, minsig=3, pairs=[], page="main", wait=False, wait_at=0.0,
         days="y", dates=[], show_list=True, all_msgs=False, csv=True, diag=False, running=False, stop=False,
         mode="loss", wo_lb=7, wo_pct=100, wo_strat="b2b")      # mode: "loss" (the old auto back-to-back loss engine) | "white" (⚪ WHITEOUT) | "black" (⚫ BLACKOUT)


# ---------------------------------------------------------------- small helpers (copied from bot.py / otctest.py, so nothing is imported from them)
def _digits(s):
    return (s or "").translate(str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789"))


def _tick(on, label):
    return ("✅ " if on else "") + label


def months_label(months):
    d = engine3.period_days(months)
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
    if days < 1 or days > E3_MAX_DAYS:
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


def day_ts(d):
    """BDT calendar date -> unix seconds of its 00:00 (UTC+6)."""
    return int(dt.datetime(d.year, d.month, d.day, tzinfo=BDT).timestamp())


def _day_of_month(d, today):
    try:
        c = dt.date(today.year, today.month, d)
    except ValueError:
        c = None
    if c is None or c > today:
        y, m = (today.year, today.month - 1) if today.month > 1 else (today.year - 1, 12)
        c = dt.date(y, m, d)
    return c


def parse_dates(text, today):
    """'17' '17,18,19' '17-19' '17/11' '2026-11-17' 'গতকাল' -> sorted list of dt.date (BDT), or None."""
    t = _digits(text).strip().lower()
    if t in ("গতকাল", "yesterday"):
        return [today - dt.timedelta(days=1)]
    if t in ("আজ", "today"):
        return [today]
    # '20-25/11' '25,26,27/11' '20-25/11/2026' -> every day on the left, in the month on the right
    mm = re.fullmatch(r"([\d,\s-]+?)\s*/\s*(\d{1,2})(?:/(\d{2,4}))?", t)
    if mm and re.search(r"[-,\s]", mm.group(1).strip()) and not re.fullmatch(r"\d{4}-\d{1,2}-\d{1,2}", mm.group(1).strip()):
        mon = int(mm.group(2))
        yr = int(mm.group(3)) if mm.group(3) else today.year
        yr = yr + 2000 if yr < 100 else yr
        if not mm.group(3) and mon > today.month:
            yr -= 1                                   # month is later in the year than now -> it means last year
        out = []
        try:
            for tok in re.split(r"[,\s]+", mm.group(1).strip()):
                if not tok:
                    continue
                r2 = re.fullmatch(r"(\d{1,2})-(\d{1,2})", tok)
                if r2:
                    a, b = int(r2.group(1)), int(r2.group(2))
                    if not (1 <= a <= b <= 31):
                        return None
                    out += [dt.date(yr, mon, x) for x in range(a, b + 1)]
                elif re.fullmatch(r"\d{1,2}", tok):
                    out.append(dt.date(yr, mon, int(tok)))
                else:
                    return None
        except (ValueError, TypeError):
            return None
        return sorted(set(out)) or None
    out = []
    for tok in re.split(r"[,\s]+", t):
        if not tok:
            continue
        m = re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", tok)
        r = re.fullmatch(r"(\d{1,2})-(\d{1,2})", tok)
        s = re.fullmatch(r"(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?", tok)
        d1 = re.fullmatch(r"(\d{1,2})", tok)
        try:
            if m:
                out.append(dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3))))
            elif s:
                y = int(s.group(3)) if s.group(3) else today.year
                y = y + 2000 if y < 100 else y
                out.append(dt.date(y, int(s.group(2)), int(s.group(1))))
            elif r:
                a, b = int(r.group(1)), int(r.group(2))
                if not (1 <= a <= b <= 31):
                    return None
                for x in range(a, b + 1):
                    out.append(_day_of_month(x, today))
            elif d1:
                out.append(_day_of_month(int(d1.group(1)), today))
            else:
                return None
        except (ValueError, TypeError):
            return None
    return sorted(set(out)) or None


def test_dates():
    today = dt.datetime.now(BDT).date()
    if E["days"] == "y":
        return [today - dt.timedelta(days=1)]
    if E["days"] == "t":
        return [today]
    return sorted(dt.date.fromisoformat(x) for x in E["dates"])


def dates_label(ds=None):
    ds = ds if ds is not None else test_dates()
    if not ds:
        return "— (তারিখ এখনও দাওনি)"
    if len(ds) == 1:
        return ds[0].strftime("%d %b")
    if all((b - a).days == 1 for a, b in zip(ds, ds[1:])):          # 14,15,16,17,18 -> "14–18 Nov"
        a, b = ds[0], ds[-1]
        if (a.year, a.month) == (b.year, b.month):
            return "%d–%d %s" % (a.day, b.day, b.strftime("%b"))
        return "%s – %s" % (a.strftime("%d %b"), b.strftime("%d %b"))
    if len({(d.year, d.month) for d in ds}) == 1:                    # 14,16,18 -> "14,16,18 Nov"
        return ",".join(str(d.day) for d in ds) + " " + ds[0].strftime("%b")
    return ", ".join(d.strftime("%d %b") for d in ds)


# ---------------------------------------------------------------- 1) list rules (copied from Engine 11: radar11.rules_from / _compose)
def rules_from(res, minsig):
    """Engine 9 result of one pair -> radar rules (100% win ratio and >= minsig signals)."""
    best = {}
    for k in res["ks"]:                                   # lowest MTG first -> it wins when several qualify
        for side in ("G", "R"):
            for r in res["per"][k][side]["rows"]:
                if r["sig"] >= minsig and r["win"] == r["sig"]:
                    best.setdefault((r["minute"], side), dict(
                        pair=res["pair"], minute=r["minute"], side=side, mtg=k, tf=res["tf"], n=r["n"],
                        atleast=False, sig=r["sig"], win=r["win"], doji=r["doji"]))
    return sorted(best.values(), key=lambda x: (x["side"] != "G", x["minute"]))


def _mins(rs, multi):
    return " ".join(":%02d(%d)%s" % (x["minute"], x["n"], ("·M%d" % x["mtg"]) if multi else "") for x in rs) or "—"


def _compose(head, entries):
    """entries: [(pair name, rules or None)] -> list of messages (<= 3900 chars). Per pair: name + green minutes + red minutes;
    the very last block merges the minutes of all pairs, in serial order, each minute once."""
    multi = len({x["mtg"] for _, rs in entries if rs for x in rs}) > 1
    blocks, allg, allr = [], set(), set()
    for name, rs in entries:
        if rs is None:
            blocks.append("💱 %s — ডেটা নেই/কম" % name)
            continue
        g = [x for x in rs if x["side"] == "G"]
        d = [x for x in rs if x["side"] == "R"]
        allg |= {x["minute"] for x in g}
        allr |= {x["minute"] for x in d}
        blocks.append("💱 %s\n🟢 %s\n🔴 %s" % (name, _mins(g, multi), _mins(d, multi)))
    fmt = lambda s_: " ".join(":%02d" % m for m in sorted(s_)) or "—"  # noqa: E731
    tail = ("━━━━━━━━━━━━\nসব পেয়ার মিলিয়ে (সিরিয়াল অনুযায়ী, প্রতিটা মিনিট একবার)\n\n"
            "🟢 UP (%d টা মিনিট)\n%s\n\n🔴 DOWN (%d টা মিনিট)\n%s" % (len(allg), fmt(allg), len(allr), fmt(allr)))
    out, cur = [], head
    for b in blocks:
        if len(cur) + len(b) + 2 > 3900:
            out.append(cur)
            cur = b
        else:
            cur += "\n\n" + b
    if len(cur) + len(tail) + 2 > 3900:
        out.append(cur)
        cur = tail
    else:
        cur += "\n\n" + tail
    out.append(cur)
    return out


# ---------------------------------------------------------------- 2) the work for ONE pair: a list for every test day (data up to the day before) + replay of that day
def load_pair(pair, dates, st):
    """DB part of compute_pair (network only): the pair's M1 candles for every test day + the back-test window."""
    days_n = engine3.period_days(st["months"])
    lo_all = day_ts(dates[0]) - (days_n + 10) * 86400
    hi_all = day_ts(dates[-1]) + 86400 + 2 * 3600
    return source.load_oc(pair, lo_all, hi_all)


def _cells(fd, fv, rows, per, S, hours, J, ks):
    """FAST helper: outcome of every (day-row, minute-slot, hour) cell at once (numpy, no per-minute loop).
    -> {(side, k): dict(s=stats-out, e=engine4-out, lvl=engine4-level, dj=engine4-doji)}, each array shaped (len(rows), J, len(hours)).
      s   = Engine 3/6 rule (doji = skipped) -> used to find the minutes whose longest one-day loss run is N
      e/lvl/dj = Engine 4 rule (doji = win)  -> used to count the signals
    Same numbers as engine3.minute_stats / engine4.outcomes, only computed for all minutes together."""
    H = np.asarray(hours)
    idx = rows[:, None, None] * S + (H[None, None, :] * per + np.arange(J)[None, :, None])
    e, ev = fd[idx], fv[idx]
    kmax = max(ks)
    xs = [(fd[idx + st_], fv[idx + st_]) for st_ in range(1, kmax + 1)]
    res = {}
    for side, s in (("G", 1), ("R", -1)):
        wins = ev & (e == s)                                   # --- stats rule: doji = skipped
        alive = ev & (e == -s)
        souts = {}
        for st_ in range(kmax + 1):
            if st_:
                x, xv = xs[st_ - 1]
                wins = wins | (alive & xv & (x == s))
                alive = alive & xv & (x == -s)
            if st_ in ks:
                o_ = np.zeros(e.shape, np.int8)
                o_[wins] = 1
                o_[alive] = -1
                souts[st_] = o_
        lvl = np.full(e.shape, -1, np.int8)                    # --- engine4 rule: doji = win
        lvl[ev & ((e == s) | (e == 0))] = 0
        dj = ev & (e == 0)
        al = ev & (e == -s)
        for st_ in range(kmax + 1):
            if st_:
                x, xv = xs[st_ - 1]
                w = al & xv & ((x == s) | (x == 0))
                dj = dj | (w & (x == 0))
                lvl[w] = st_
                al = al & xv & (x == -s)
            if st_ in ks:
                o_ = np.zeros(e.shape, np.int8)
                o_[lvl >= 0] = 1
                o_[al] = -1
                res[(side, st_)] = dict(s=souts[st_], e=o_, lvl=lvl.copy(), dj=dj.copy())
    return res


def _b2b_day(sout):
    """Longest loss run inside ONE day for every minute slot (same as engine3._fast_streaks' first number). sout: (days, J, hours) -> (J,)."""
    nd, J, nh = sout.shape
    dc = np.zeros((nd, J), np.int32)
    best = np.zeros((nd, J), np.int32)
    for h in range(nh):
        v = sout[:, :, h]
        dc = np.where(v == -1, dc + 1, np.where(v == 1, 0, dc))
        np.maximum(best, dc, out=best)
    return best.max(axis=0)


def _signals(eout, edj, js, n_loss, atleast):
    """Signals of the chosen minute slots js (scope 'day': the streak restarts every day), all slots together.
    -> (sig, win, doji) arrays, one number per slot. Same counting as engine4.find_signals."""
    E, DJ = eout[:, js, :], edj[:, js, :]
    nd, ns, nh = E.shape
    streak = np.zeros((nd, ns), np.int32)
    sig = np.zeros(ns, np.int64)
    win = np.zeros(ns, np.int64)
    doji = np.zeros(ns, np.int64)
    for h in range(nh):
        v = E[:, :, h]
        due = (streak >= n_loss) if atleast else (streak == n_loss)
        sg = due & (v != 0)
        wn = sg & (v == 1)
        sig += sg.sum(0)
        win += wn.sum(0)
        doji += (wn & DJ[:, :, h]).sum(0)
        streak = np.where(v == -1, streak + 1, np.where(v == 1, 0, streak))
    return sig, win, doji


def compute_pair(pair, dates, st, data=None):
    """Reads the pair's M1 candles once. For every test day D: (a) the back-test list is built ONLY from candles before 00:00 of D
    (so the test day can never leak into its own list), exactly like Engine 11 with 'custom date = D-1'; (b) that list is replayed on
    day D with the same code as /otctest. -> dict(pair, lists{date: dict|None}, sigs, no_data[date], partial[(date, hh:mm)], missing).

    FAST VERSION (same results as before, checked number by number): the outcome of every minute / hour / day is worked out ONCE for the
    whole data (all minutes together, numpy) and every test day only takes its own window out of it. The old way rebuilt everything
    for every test day and looped minute by minute in Python."""
    tf, minn = st["tf"], st["minn"]
    days_n = engine3.period_days(st["months"])
    out = dict(pair=pair, lists={}, sigs=[], no_data=[], partial=[], missing=0)
    dg = out["diag"] = dict(back=[], test=[], nd=[]) if st.get("diag") else None      # 🩺 reason report data (only when the button is ticked)
    lo_all = day_ts(dates[0]) - (days_n + 10) * 86400
    hi_all = day_ts(dates[-1]) + 86400 + 2 * 3600                  # 2 more hours: MTG steps of the last candles
    ts, o, c = data if data is not None else source.load_oc(pair, lo_all, hi_all)
    if len(ts) == 0:
        out["no_data"] = list(dates)
        out["lists"] = {d: None for d in dates}
        return out
    ts, o, c = np.asarray(ts), np.asarray(o), np.asarray(c)
    lt, dd = engine3.to_tf(ts, o, c, tf)
    if len(lt) == 0:
        out["lists"] = {d: None for d in dates}
        return out
    d0, dirm, val = engine3.build_grid(lt, dd, tf)
    nd = dirm.shape[0]
    hours = engine3.hours_for(pair)
    S, per = 1440 // tf, 60 // tf
    J = len(range(0, 60, tf))
    MK = engine3.MAXK
    ks = sorted(st["mtg"])
    fd = np.concatenate((dirm.reshape(-1), np.zeros(MK, np.int8))).astype(np.int8)
    fv = np.concatenate((val.reshape(-1), np.zeros(MK, bool)))
    full = _cells(fd, fv, np.arange(nd), per, S, hours, J, ks)      # all days, all minutes, both sides, chosen MTG levels
    lt_day = lt // 86400
    day_rules = {}
    for d in dates:
        hi_ts = day_ts(d)                                           # candles strictly BEFORE the test day
        lo_ts = hi_ts - (days_n + 10) * 86400
        hi_day = (hi_ts + OFF) // 86400
        lo_day = hi_day - (days_n + 10)
        m_a, m_b = int(np.searchsorted(ts, lo_ts, "left")), int(np.searchsorted(ts, hi_ts, "left"))
        a, b = int(np.searchsorted(lt_day, lo_day, "left")), int(np.searchsorted(lt_day, hi_day, "left"))
        if (m_b - m_a) < 500 or b <= a:
            out["lists"][d] = None
            day_rules[d] = []
            continue
        d0_w = int(lt_day[a])                                       # first day of this window (like the old per-day grid)
        r0, r1 = max(lo_day - d0, 0), min(hi_day - d0, nd)
        days_abs = engine3.pick_days(None, val[r0:r1], tf, st["months"], hours) + r0
        if len(days_abs) == 0:
            out["lists"][d] = None
            day_rules[d] = []
            continue
        # the last row of the window must not look into the test day (MTG steps past midnight): recompute only that row
        r_last = int(lt_day[b - 1]) - d0
        pos = np.flatnonzero(days_abs == r_last)
        fix = None
        if len(pos):
            fdT = np.concatenate((fd[:(r_last + 1) * S], np.zeros(MK, np.int8)))
            fvT = np.concatenate((fv[:(r_last + 1) * S], np.zeros(MK, bool)))
            fix = _cells(fdT, fvT, np.array([r_last]), per, S, hours, J, ks)
        per_k = {}
        for k in ks:
            sides = {}
            for side in ("G", "R"):
                so = full[(side, k)]["s"][days_abs]
                eo = full[(side, k)]["e"][days_abs]
                dj_ = full[(side, k)]["dj"][days_abs]
                if fix is not None:
                    so[pos[0]] = fix[(side, k)]["s"][0]
                    eo[pos[0]] = fix[(side, k)]["e"][0]
                    dj_[pos[0]] = fix[(side, k)]["dj"][0]
                b2b = _b2b_day(so)                                           # longest one-day loss run of every minute = that minute's own N
                rows = []
                for nn in sorted({int(v) for v in b2b.tolist() if v >= minn}):
                    js = np.flatnonzero(b2b == nn)
                    sg, wn, dj_n = _signals(eo, dj_, js, nn, False)
                    for q, j in enumerate(js):
                        rows.append(dict(minute=int(j) * tf, n=nn, sig=int(sg[q]), win=int(wn[q]), loss=int(sg[q] - wn[q]), doji=int(dj_n[q]),
                                         missing=0, signals=[]))
                sides[side] = dict(lo=(min(r_["n"] for r_ in rows) if rows else None), rows=rows)
                if dg is not None:
                    dg["back"].append(dict(date=d, pair=pair, k=k, side=side, J=int(len(b2b)), below=int((b2b < minn).sum()),
                                           nvals=[int(v) for v in b2b.tolist()], ndays=int(len(days_abs)),
                                           rows=[(r_["minute"], r_["n"], r_["sig"], r_["win"]) for r_ in rows]))
            per_k[k] = sides
        days_rel = days_abs + d0 - d0_w
        res = dict(pair=pair, tf=tf, months=st["months"], d0=d0_w, days=days_rel, ks=ks, n_loss=None, scope="day", atleast=False, per=per_k)
        first_have = int((int(ts[m_a]) + OFF) // 86400) - d0_w
        first_want = int(days_rel[-1]) - days_n + 1
        short = None
        if SHOW_SHORT_WARN and first_have - first_want > 3:                             # > 3 days missing (weekend gaps are not counted)
            short = dict(want=days_n, got=int(days_rel[-1]) - int(days_rel[0]) + 1)
        rules = rules_from(res, st["minsig"])
        out["lists"][d] = dict(rules=rules, days=len(days_rel), short=short,
                               first=engine3.day_date(d0_w, days_rel[0]), last=engine3.day_date(d0_w, days_rel[-1]))
        day_rules[d] = rules
    # ---- replay (same rule as /otctest.replay, one pair) - uses the same all-days arrays
    for d in dates:
        rs = day_rules.get(d) or []
        if not rs:
            continue
        row = (day_ts(d) + OFF) // 86400 - d0
        if row < 0 or row >= nd or not val[row].any():
            out["no_data"].append(d)
            if dg is not None:
                for r in rs:
                    dg["test"].append(dict(date=d, pair=pair, side=r["side"], minute=r["minute"], mtg=r["mtg"], n=r["n"], bt_sig=r["sig"], bt_win=r["win"],
                                           maxrun=None, fired=0, win=0, loss=0, status="NO_DATA"))
            continue
        i_last = int(np.searchsorted(lt_day, (day_ts(d) + OFF) // 86400, "right")) - 1
        last_loc = int(lt[i_last])
        if last_loc < day_ts(d) + OFF + 23 * 3600:                  # candles end before the 23:00 hour -> day not complete
            out["partial"].append((d, dt.datetime.fromtimestamp(last_loc - OFF, BDT).strftime("%H:%M")))
        for r in rs:
            cell = full[(r["side"], r["mtg"])]
            jj = r["minute"] // tf
            res_, lvl, dj = cell["e"][row, jj], cell["lvl"][row, jj], cell["dj"][row, jj]
            streak, loss_h = 0, []
            nn = r["n"]                                             # this slot's own (auto) loss count
            n_before, mx, miss_before = len(out["sigs"]), 0, out["missing"]
            for j, h in enumerate(hours):
                v = int(res_[j])
                due = streak == nn
                if v == 0:
                    if due:
                        out["missing"] += 1
                    continue
                if due:
                    out["sigs"].append(dict(ts=day_ts(d) + h * 3600 + r["minute"] * 60, date=d, pair=pair, side=r["side"], minute=r["minute"],
                                            hour=h, mtg=r["mtg"], n=nn, res=v, lvl=int(lvl[j]), doji=bool(dj[j]), streak=streak,
                                            loss_hours=list(loss_h)))
                if v == -1:
                    streak += 1
                    mx = max(mx, streak)
                    loss_h.append(h)
                else:
                    streak, loss_h = 0, []
            if dg is not None:
                new = out["sigs"][n_before:]
                w_ = sum(1 for x in new if x["res"] == 1)
                dg["test"].append(dict(date=d, pair=pair, side=r["side"], minute=r["minute"], mtg=r["mtg"], n=nn, bt_sig=r["sig"], bt_win=r["win"],
                                       maxrun=mx, fired=len(new), win=w_, loss=len(new) - w_, endstreak=streak,
                                       missing=out["missing"] - miss_before,
                                       status=("FIRED" if new else ("RUN_SHORT" if mx < nn else "RUN_NO_NEXT"))))
    return out


# ---------------------------------------------------------------- 2b) ⚪ WHITEOUT mode (same rule as the OTC signal bot's fs_compute_rel / fs_eval, same=True)
# Reference candle = candle q. Entry candles = q+1 (direct), q+2 (MTG 1), q+3 (MTG 2) ... An Entry candle with the SAME colour as the Reference = WIN
# (the first one that matches wins, the rest are not looked at); no match in any attempt = LOSS. A doji Reference or a missing candle = invalid
# (never a WIN or a LOSS). A slot is listed when, over the lookback days BEFORE the test day, (wins / valid days) >= the confirmation % and enough
# days are valid. The list of a test day only uses days before it, then the same slots are replayed on the test day itself.
def load_pair_wo(pair, dates, st):
    """DB part of compute_pair_wo: the pair's M1 candles for every test day + the lookback days before the first one."""
    step = 7 if st["wo_strat"] == "sd" else 1
    lo_all = day_ts(dates[0]) - (st["wo_lb"] * step + 3) * 86400
    hi_all = day_ts(dates[-1]) + 86400 + 2 * 3600
    return source.load_oc(pair, lo_all, hi_all)


def _wo_hist_dates(d, st):
    step = 7 if st["wo_strat"] == "sd" else 1                     # sd = SAME DAY (same weekday, N weeks back), b2b = BACK-TO-BACK (N days in a row)
    return [d - dt.timedelta(days=step * k) for k in range(1, st["wo_lb"] + 1)]


def _rel_levels(dirm, val, k, same=True):
    """Outcome of EVERY (day, candle) as a Reference, all at once (numpy). dirm/val: (days, S). -> int8 (days, S):
    -2 = invalid (doji / missing Reference, or a missing Entry candle before a win), -1 = LOSS, e = WIN on Entry number e (0 = direct, 1 = MTG 1 ...)."""
    nd, S = dirm.shape
    refv = val & (dirm != 0)
    lev = np.full((nd, S), -2, np.int8)
    alive = refv.copy()
    for e in range(k + 1):
        sh = e + 1
        x = np.zeros_like(dirm)
        xv = np.zeros_like(val)
        if sh < S:
            x[:, :S - sh] = dirm[:, sh:]
            xv[:, :S - sh] = val[:, sh:]
        tgt = dirm if same else -dirm                                 # WHITEOUT: same colour as the Reference, BLACKOUT: the opposite colour
        hit = alive & xv & (x == tgt)
        lev[hit] = e
        alive = alive & xv & (x != tgt)
    lev[alive] = -1
    return lev


def compute_pair_wo(pair, dates, st, data=None):
    """WHITEOUT / BLACKOUT (st["mode"]) list + replay for ONE pair. Same return shape as compute_pair (lists / sigs / no_data / partial / missing)."""
    tf, n, pct = st["tf"], st["wo_lb"], st["wo_pct"]
    ks = sorted(st["mtg"])
    out = dict(pair=pair, lists={}, sigs=[], no_data=[], partial=[], missing=0, diag=None)
    ts, o, c = data if data is not None else load_pair_wo(pair, dates, st)
    if len(ts) == 0:
        out["no_data"] = list(dates)
        out["lists"] = {d: None for d in dates}
        return out
    ts, o, c = np.asarray(ts), np.asarray(o), np.asarray(c)
    lt, dd = engine3.to_tf(ts, o, c, tf)
    if len(lt) == 0:
        out["lists"] = {d: None for d in dates}
        return out
    d0, dirm, val = engine3.build_grid(lt, dd, tf)
    nd = dirm.shape[0]
    S, per = 1440 // tf, 60 // tf
    hours = engine3.hours_for(pair)
    ok_slot = np.zeros(S, bool)                                       # the ENTRY candle must start in the pair's trading hours
    for q in range(S - 1):
        ok_slot[q] = ((q + 1) // per) in hours
    same = st.get("mode") != "black"
    lev = {k: _rel_levels(dirm, val, k, same) for k in ks}
    dg = out["diag"] = dict(back=[], test=[]) if st.get("diag") else None
    lt_day = lt // 86400
    min_valid = max(1, int(np.ceil(n * WO_MIN_VALID_PCT / 100.0 - 1e-9)))
    day_rules = {}
    for d in dates:
        hist = _wo_hist_dates(d, st)
        rows = [int((day_ts(x) + OFF) // 86400 - d0) for x in hist]
        rows = [r_ for r_ in rows if 0 <= r_ < nd and val[r_].any()]
        if not rows:
            out["lists"][d] = None
            day_rules[d] = []
            continue
        rules, taken = [], set()
        for k in ks:                                                  # lowest MTG first -> it wins when several qualify (same as the loss mode)
            L = lev[k][rows]
            vc = (L >= -1).sum(0)
            wc = (L >= 0).sum(0)
            okk = ok_slot.copy()
            okk[S - k - 1:] = False                                   # the Reference and ALL entry candles must fit in the same day
            okq = okk & (vc >= min_valid) & (wc * 100 >= pct * vc - 1e-9) & (vc > 0)
            if dg is not None:
                pcs = np.where(vc > 0, 100.0 * wc / np.maximum(vc, 1), 0.0)
                cand = okk & (vc > 0)
                dg["back"].append(dict(date=d, pair=pair, k=k, days=len(rows), cand=int(cand.sum()),
                                       listed=int(okq.sum()), low_valid=int((cand & (vc < min_valid)).sum()),
                                       below_pct=int((cand & (vc >= min_valid) & ~okq).sum()),
                                       h100=int((cand & (pcs >= 99.999)).sum()), h80=int((cand & (pcs >= 80)).sum()), h60=int((cand & (pcs >= 60)).sum())))
            for q in np.flatnonzero(okq):
                q = int(q)
                if q in taken:
                    continue
                taken.add(q)
                rules.append(dict(q=q, k=k, wins=int(wc[q]), valid=int(vc[q]), pct=int(round(100.0 * wc[q] / vc[q])),
                                  lvls=[int((L[:, q] == e).sum()) for e in range(k + 1)], entry=(q + 1) * tf))
        rules.sort(key=lambda r_: (r_["entry"], r_["k"]))
        out["lists"][d] = dict(rules=rules, days=len(rows), short=None, first=min(hist), last=max(hist))
        day_rules[d] = rules
    for d in dates:                                                   # replay on the test day itself
        rs = day_rules.get(d) or []
        if not rs:
            continue
        row = int((day_ts(d) + OFF) // 86400 - d0)
        if row < 0 or row >= nd or not val[row].any():
            out["no_data"].append(d)
            if dg is not None:
                for r in rs:
                    dg["test"].append(dict(date=d, pair=pair, entry=(r["q"] + 1) * tf, k=r["k"], wins=r["wins"], valid=r["valid"], pct=r["pct"], status="NO_DATA_TEST_DAY"))
            continue
        i_last = int(np.searchsorted(lt_day, (day_ts(d) + OFF) // 86400, "right")) - 1
        last_loc = int(lt[i_last])
        if last_loc < day_ts(d) + OFF + 23 * 3600:                    # candles end before the 23:00 hour -> day not complete
            out["partial"].append((d, dt.datetime.fromtimestamp(last_loc - OFF, BDT).strftime("%H:%M")))
        for r in rs:
            q = r["q"]
            L = int(lev[r["k"]][row, q])
            e = q + 1
            if L == -2:
                doji_ref = bool(val[row, q] and dirm[row, q] == 0)
                if not doji_ref:                                      # doji Reference = no trade; anything else invalid = candle missing
                    out["missing"] += 1
                if dg is not None:
                    dg["test"].append(dict(date=d, pair=pair, entry=e * tf, k=r["k"], wins=r["wins"], valid=r["valid"], pct=r["pct"],
                                           status=("NO_TRADE_DOJI_REFERENCE" if doji_ref else "SKIPPED_CANDLE_MISSING")))
                continue
            if dg is not None:
                dg["test"].append(dict(date=d, pair=pair, entry=e * tf, k=r["k"], wins=r["wins"], valid=r["valid"], pct=r["pct"],
                                       status=("WIN_E%d" % L) if L >= 0 else "LOSS"))
            up = int(dirm[row, q]) == 1
            out["sigs"].append(dict(ts=day_ts(d) + e * tf * 60, date=d, pair=pair, side=("G" if up == same else "R"),
                                    minute=(e % per) * tf, hour=e // per, mtg=r["k"], n=0, res=(1 if L >= 0 else -1), lvl=max(L, 0),
                                    doji=False, streak=0, loss_hours=[], pct=r["pct"], lb=n))
    return out


# ---------------------------------------------------------------- 3) texts
def _mtg_join(st):
    return "+".join(MTG_LB[k] for k in sorted(st["mtg"]))


def head_line(st):
    return "%d মিনিট • %s • %s • অটো লস (কমপক্ষে %d থেকে, মিনিটের পাশের (৩) = ৩ লসের পর) • কমপক্ষে %d সিগন্যাল, ১০০%% উইন" % (
        st["tf"], months_label(st["months"]), _mtg_join(st), st["minn"], st["minsig"])


def head_line_wo(st):
    return WO_MODES[st["mode"]][0] + " " + WO_MODES[st["mode"]][1] + " • %d মিনিট • %s • %s • কনফার্মেশন %d%%" % (
        st["tf"], ("গত %d দিন (পরপর)" % st["wo_lb"]) if st["wo_strat"] == "b2b" else ("গত %d সপ্তাহের একই বার" % st["wo_lb"]),
        _mtg_join(st), st["wo_pct"])


def list_texts_wo(d, results, st):
    """The WHITEOUT list of ONE test day: the same short line as the OTC signal bot, 'M1 PAIR ENTRY-TIME PERCENT' (no direction: it comes from the Reference candle)."""
    rows, spans, nodata = [], [], []
    for r in results:
        x = r["lists"].get(d)
        if x is None:
            nodata.append(pairs.pretty(r["pair"]))
            continue
        spans += [x["first"], x["last"]]
        for u in x["rules"]:
            rows.append((u["entry"], pairs.pretty(r["pair"]), u))
    rows.sort(key=lambda t_: (t_[0], t_[1]))
    head = "%s ইঞ্জিন ১৫ %s তালিকা — %s-এর টেস্টের জন্য\n%s\n📆 হিসাব হয়েছে: %s\nমোট সিগন্যাল: %d" % (
        WO_MODES[st["mode"]][0], WO_MODES[st["mode"]][1], d.strftime("%d %b %Y"), head_line_wo(st),
        ("%s → %s (টেস্টের আগের দিনগুলো)" % (min(spans).isoformat(), max(spans).isoformat())) if spans else "ডেটা পাওয়া যায়নি", len(rows))
    if nodata:
        head += "\n⚠️ ডেটা নেই/কম: " + ", ".join(nodata)
    lines = []
    for ent, name, u in rows:
        ln = "M%d %s %02d:%02d %d%%" % (st["tf"], name, ent // 60, ent % 60, u["pct"])
        if u["k"]:
            ln += " [" + "|".join(str(v) for v in u["lvls"]) + "]"
        lines.append(ln)
    out, cur = [], head + "\n"
    for ln in lines:
        if len(cur) + len(ln) + 1 > 3900:
            out.append(cur)
            cur = ""
        cur += ln + "\n"
    out.append(cur)
    return out


def fmt_signal_wo(s, st):
    side = UP if s["side"] == "G" else DOWN
    return "%s টেস্ট (রিপ্লে) • %s %s • %s\n💱 %s   ⏰ %02d:%02d (UTC+6)\n%s\n⏱ টাইম ফ্রেম: %d মিনিট\n🔁 MTG: %s\nℹ️ আগের ক্যান্ডেল যেদিকে গেছে %s • তালিকায় মিল %d%%" % (
        "🧪 OTC" if pairs.is_otc(s["pair"]) else "📈 রিয়েল", WO_MODES[st["mode"]][0], WO_MODES[st["mode"]][1], s["date"].strftime("%d %b"), pairs.pretty(s["pair"]), s["hour"], s["minute"],
        side, st["tf"], _mtg_txt(s["mtg"]), ("সেদিকেই Entry" if st["mode"] == "white" else "তার উল্টোদিকে Entry"), s["pct"])


def list_texts(d, results, st):
    """The back-test list of ONE test day (same layout as /engine11, so it can also be pasted into /otctest)."""
    entries, spans, short_notes = [], [], []
    total = 0
    for r in results:
        x = r["lists"].get(d)
        entries.append((pairs.pretty(r["pair"]), None if x is None else x["rules"]))
        if x:
            total += len(x["rules"])
            spans += [x["first"], x["last"]]
            if x["short"]:
                short_notes.append("⚠️ %s: %d দিনের ডেটা চেয়েছিলে, ডাটাবেজে পেয়েছি প্রায় %d দিন — যেটুকু পেয়েছি সেটুকু দিয়েই ব্যাক-টেস্ট চালিয়েছি।" % (
                    pairs.pretty(r["pair"]), x["short"]["want"], x["short"]["got"]))
    head = "🎯 ইঞ্জিন ১৫ তালিকা — %s-এর টেস্টের জন্য\n%s\n📆 ব্যাক-টেস্ট হয়েছে: %s\nমোট রাডার স্লট: %d" % (
        d.strftime("%d %b %Y"), head_line(st),
        ("%s → %s (টেস্টের আগের দিন পর্যন্ত)" % (min(spans).isoformat(), max(spans).isoformat())) if spans else "ডেটা পাওয়া যায়নি", total)
    if short_notes:
        head += "\n\n" + "\n".join(short_notes)
    texts = _compose(head, entries)
    if any(pairs.is_otc(r["pair"]) for r in results):
        texts[0] = "🧪 OTC মার্কেট (ডাটাবেজ থেকে)\n\n" + texts[0]
    return texts


def _mtg_txt(k):
    return "নেই" if k == 0 else "সর্বোচ্চ %d ধাপ (পরের %d ক্যান্ডেল)" % (k, k)


def fmt_signal(s, st):
    side = UP if s["side"] == "G" else DOWN
    done = ", ".join("%02d:%02d" % (h, s["minute"]) for h in s["loss_hours"][-max(s["n"], 1):])
    return ("%s টেস্ট (রিপ্লে) • %s\n💱 %s   ⏰ %02d:%02d (UTC+6)\n%s\n⏱ টাইম ফ্রেম: %d মিনিট\n🔁 MTG: %s\nℹ️ এই স্লটে পরপর %d লস: %s" % (
        "🧪 OTC" if pairs.is_otc(s["pair"]) else "📈 রিয়েল", s["date"].strftime("%d %b"), pairs.pretty(s["pair"]), s["hour"], s["minute"],
        side, st["tf"], _mtg_txt(s["mtg"]), s["streak"], done))


def fmt_result(s, tally):
    head = "%s | %02d:%02d | %s" % (pairs.pretty(s["pair"]), s["hour"], s["minute"], "UP" if s["side"] == "G" else "DOWN")
    if s["res"] == 1:
        t = "✅ WIN (%s%s)\n%s" % ("Non-MTG" if s["lvl"] == 0 else "MTG%d" % s["lvl"], ", ডোজি" if s["doji"] else "", head)
    else:
        t = "❌ LOSS\n%s" % head
    return t + "\n📅 এই দিনের হিসাব এ পর্যন্ত: ✅ %d • ❌ %d" % (tally[0], tally[1])


def stats(sigs):
    w = [s for s in sigs if s["res"] == 1]
    lv = {}
    for s in w:
        lv[s["lvl"]] = lv.get(s["lvl"], 0) + 1
    return len(sigs), len(w), len(sigs) - len(w), lv


def _lv_txt(lv):
    return " • ".join("%s %d" % ("সরাসরি উইন" if k == 0 else "MTG%d উইন" % k, lv[k]) for k in sorted(lv)) or "—"


def _row_icon(s):
    if s["res"] != 1:
        return "❌"
    return "✅" + SUP.get(s["lvl"], "") if s["lvl"] else "✅"


def _day_messages(sigs, st, d, width):
    """ONE test day -> list of HTML messages: the date heading + that day's signal rows (timeframe, pair, time, direction, result).
    A day that does not fit in one message is split; every part repeats the date heading."""
    rows = ["M%d %s %02d:%02d %s %s" % (st["tf"], pairs.pretty(s["pair"]).ljust(width), s["hour"], s["minute"],
                                       ("BUY" if s["side"] == "G" else "PUT"), _row_icon(s))
            for s in sorted((x for x in sigs if x["date"] == d), key=lambda x: (x["hour"], x["minute"], x["pair"]))]
    head = "📅 - %s\n▬▬▬▬▬▬▬▬▬ • ▬▬▬▬▬▬▬▬▬\n" % d.strftime("%Y.%m.%d")
    parts, cur, size = [], [], 0
    for r in rows:
        if cur and size + len(r) + 1 > 3300:
            parts.append(cur)
            cur, size = [], 0
        cur.append(r)
        size += len(r) + 1
    if cur:
        parts.append(cur)
    out = []
    for i, part in enumerate(parts):
        h = head if len(parts) == 1 else head + "(%d/%d)\n" % (i + 1, len(parts))
        out.append(h + "<pre>%s</pre>" % html.escape("\n".join(part), quote=False))
    if out:                                                    # day totals under the LAST part, only up to the chosen MTG level
        out[-1] += _day_totals([x for x in sigs if x["date"] == d], st)
    return out


def _day_totals(day_sigs, st):
    """Bottom block of a day message: total signals, win per level (Non-MTG .. highest chosen MTG), loss, win ratio."""
    n, w, lo, lv = stats(day_sigs)
    kmax = max(st["mtg"]) if st.get("mtg") else 0
    kmax = max([kmax] + list(lv))
    lines = ["", "📊 <b>মোট সিগন্যাল: %d</b>" % n]
    for k in range(kmax + 1):
        lines.append("✅ %s উইন: <b>%d</b>" % ("নন-MTG" if k == 0 else "MTG%d" % k, lv.get(k, 0)))
    lines.append("❌ লস: <b>%d</b>" % lo)
    lines.append("🎯 উইন রেশিও: <b>%.1f%%</b>" % (100.0 * w / n if n else 0.0))
    return "\n".join(lines)


def _pack(lines):
    """plain lines (escaped here) -> messages <= 3900 chars, sent with parse_mode HTML."""
    out, cur = [], ""
    for ln in lines:
        ln = html.escape(ln, quote=False)
        if cur and len(cur) + len(ln) + 1 > 3900:
            out.append(cur)
            cur = ""
        cur += ln + "\n"
    if cur.strip():
        out.append(cur)
    return out


def summary_texts(sigs, info, st, dates, slots):
    """Messages are sent with parse_mode HTML, in this order:
    1) the summary (title, settings, total, win ratio, per-day numbers)  2) ONE message (or more if long) per test day: date + its signals
    3) the loss list + notes."""
    n, w, l, lv = stats(sigs)
    otc = any(pairs.is_otc(p) for p in st["pairs"])
    wo = st.get("mode") in WO_MODES
    L = ["📊 ইঞ্জিন ১৫ %s%s টেস্ট রিপোর্ট • %s" % ((WO_MODES[st["mode"]][0] + " " + WO_MODES[st["mode"]][1] + " ") if wo else "", "OTC" if otc else "রিয়েল", dates_label(dates)),
         head_line_wo(st) if wo else "%d মিনিট • %s • %s • অটো লস (কমপক্ষে %d থেকে — প্রতিটা স্লট নিজের লস সংখ্যায়)" % (st["tf"], months_label(st["months"]), _mtg_join(st), st["minn"]),
         "%d পেয়ার • %s: %s" % (len(st["pairs"]), "সিগন্যাল স্লট" if wo else "রাডার স্লট", " • ".join("%s: %d" % (d.strftime("%d %b"), slots.get(d, 0)) for d in dates)),
         "ℹ️ প্রতিটা দিনের তালিকা শুধু তার আগের দিনগুলোর ডেটা দিয়ে বানানো" if wo else "ℹ️ প্রতিটা দিনের তালিকা শুধু তার আগের দিন পর্যন্ত ডেটা দিয়ে বানানো", ""]
    if n == 0:
        L.append("এই দিন(গুলো)তে কোনো সিগন্যাল হয়নি।")
    else:
        L.append("মোট সিগন্যাল: %d\n✅ উইন %d (%s)\n❌ লস %d\n🎯 উইন রেশিও: %.1f%%" % (n, w, _lv_txt(lv), l, 100.0 * w / n))
    if n and not wo:
        by_n = {}
        for s_ in sigs:
            t_ = by_n.setdefault(s_["n"], [0, 0])
            t_[0 if s_["res"] == 1 else 1] += 1
        L += ["", "লসের সংখ্যা অনুযায়ী:"]
        for k_ in sorted(by_n):
            a_, b_ = by_n[k_]
            L.append("  %d লসের পর: %d সিগন্যাল • ✅ %d • ❌ %d" % (k_, a_ + b_, a_, b_))
    if len(dates) > 1 and n:
        L += ["", "দিন ধরে:"]
        for d in dates:
            a, b, c_, _ = stats([s for s in sigs if s["date"] == d])
            L.append("  %s: %d সিগন্যাল • ✅ %d • ❌ %d%s" % (d.strftime("%d %b"), a, b, c_, (" • %.0f%%" % (100.0 * b / a)) if a else ""))
    out = _pack(L)                                              # 1) summary message(s)
    if n:                                                       # 2) one message per day: date + its signals
        width = max(len(pairs.pretty(s["pair"])) for s in sigs)
        for d in sorted({s["date"] for s in sigs}):
            out += _day_messages(sigs, st, d, width)
    tail = []                                                   # 3) losses + notes
    bad = [s for s in sigs if s["res"] == -1]
    if bad:
        tail.append("❌ লসগুলো:")
        for s in bad:
            tail.append("  %s %02d:%02d %s %s" % (s["date"].strftime("%d %b"), s["hour"], s["minute"], pairs.pretty(s["pair"]), "UP" if s["side"] == "G" else "DOWN"))
    notes = []
    if info["nolist"]:
        notes.append("⚠️ তালিকা বানানোর মতো ডেটা ছিল না: %d টা (পেয়ার/দিন), যেমন %s %s।" % (
            len(info["nolist"]), pairs.pretty(info["nolist"][0][0]), info["nolist"][0][1].strftime("%d %b")))
    if info["no_data"]:
        nd = sorted({d for _, d in info["no_data"]})
        notes.append("⚠️ টেস্টের দিনের ক্যান্ডেল নেই: %d টা (পেয়ার/দিন), তারিখ: %s। ওই দিনের ক্যান্ডেল ডাটাবেজে এখনো জমা হয়নি।" % (
            len(info["no_data"]), ", ".join(d.strftime("%d %b") for d in nd)))
    if info["partial"]:
        notes.append("⚠️ অসম্পূর্ণ দিন: %d টা (পেয়ার/দিন), যেমন %s %s-এর ডেটা শেষ %s পর্যন্ত। বাকি ঘণ্টার সিগন্যাল ধরা হয়নি।" % (
            len(info["partial"]), pairs.pretty(info["partial"][0][0]), info["partial"][0][1].strftime("%d %b"), info["partial"][0][2]))
    if info["missing"]:
        notes.append("ℹ️ ক্যান্ডেল না থাকায় %d টা সিগন্যাল বাদ গেছে।" % info["missing"])
    if notes:
        tail += ([""] if tail else []) + notes
    out += _pack(tail)
    return out


def make_csv_wo(sigs):
    bio = io.StringIO()
    w = csv.writer(bio)
    w.writerow(["date", "time_bdt", "pair", "direction", "result", "win_level", "list_match_pct", "lookback_days"])
    for s in sigs:
        w.writerow([s["date"].isoformat(), "%02d:%02d" % (s["hour"], s["minute"]), pairs.pretty(s["pair"]), "UP" if s["side"] == "G" else "DOWN",
                    "WIN" if s["res"] == 1 else "LOSS", (("Non-MTG" if s["lvl"] == 0 else "MTG%d" % s["lvl"]) if s["res"] == 1 else ""), s["pct"], s["lb"]])
    return ("\ufeff" + bio.getvalue()).encode("utf-8")


def make_csv(sigs):
    bio = io.StringIO()
    w = csv.writer(bio)
    w.writerow(["date", "time_bdt", "pair", "direction", "result", "win_level", "doji_win", "losses_before", "auto_n"])
    for s in sigs:
        w.writerow([s["date"].isoformat(), "%02d:%02d" % (s["hour"], s["minute"]), pairs.pretty(s["pair"]), "UP" if s["side"] == "G" else "DOWN",
                    "WIN" if s["res"] == 1 else "LOSS", ("Non-MTG" if s["lvl"] == 0 else "MTG%d" % s["lvl"]) if s["res"] == 1 else "", int(s["doji"]), s["streak"], s["n"]])
    return ("\ufeff" + bio.getvalue()).encode("utf-8")


# ---------------------------------------------------------------- 4) settings screen
def make_diag_wo(results, st, dates, info, slots, sigs):
    """🩺 reason report of the WHITEOUT / BLACKOUT modes -> (text bytes, csv bytes). Built from the data compute_pair_wo collected."""
    ic, nm, _bn = WO_MODES[st["mode"]]
    L = ["ENGINE 15 %s REASON REPORT" % nm, "=" * 60,
         "Rule: Reference candle = the candle before the Entry time. %s: an Entry candle with the %s colour as the Reference = WIN; the first match wins, no match in any attempt = LOSS."
         % (nm, "SAME" if st["mode"] == "white" else "OPPOSITE"),
         "A doji Reference or a missing candle is never a WIN or a LOSS.",
         "Settings: M%d, %s, lookback %d %s, confirmation %d%%, MTG %s, min valid days %d%% of the lookback" % (
             st["tf"], nm, st["wo_lb"], "days (back-to-back)" if st["wo_strat"] == "b2b" else "weeks (same weekday)", st["wo_pct"], _mtg_join(st), WO_MIN_VALID_PCT),
         "Test days: %s | pairs: %d" % (dates_label(dates), len(st["pairs"])), ""]
    back = [b for r in results if r.get("diag") for b in r["diag"]["back"]]
    test = [t for r in results if r.get("diag") for t in r["diag"]["test"]]
    L += ["1) LIST BUILDING (per test day, all pairs and MTG levels together)", "-" * 60,
          "date        slots_checked  listed  too_few_valid_days  below_confirmation  | slots with match >=100%  >=80%  >=60%"]
    for d in dates:
        bs = [b for b in back if b["date"] == d]
        if not bs:
            L.append("%s  no list (no history candles before this day)" % d.isoformat())
            continue
        g = lambda key: sum(b[key] for b in bs)  # noqa: E731
        L.append("%s  %13d  %6d  %18d  %18d  | %24d  %5d  %5d" % (d.isoformat(), g("cand"), g("listed"), g("low_valid"), g("below_pct"), g("h100"), g("h80"), g("h60")))
    L += ["", "2) REPLAY ON THE TEST DAY", "-" * 60]
    tot = {}
    for t in test:
        key = "WIN" if t["status"].startswith("WIN") else t["status"]
        tot[key] = tot.get(key, 0) + 1
    w, lo = tot.get("WIN", 0), tot.get("LOSS", 0)
    L.append("signals fired: %d | WIN %d | LOSS %d | win ratio %s" % (w + lo, w, lo, ("%.1f%%" % (100.0 * w / (w + lo))) if (w + lo) else "-"))
    for key in ("NO_TRADE_DOJI_REFERENCE", "SKIPPED_CANDLE_MISSING", "NO_DATA_TEST_DAY"):
        if tot.get(key):
            L.append("%s: %d" % (key, tot[key]))
    fired = [t for t in test if t["status"].startswith("WIN") or t["status"] == "LOSS"]
    if fired:
        exp = sum(t["pct"] for t in fired) / len(fired)
        L.append("average match %% these slots had in the lookback: %.1f%% -> real result on the test day: %.1f%%" % (exp, 100.0 * w / len(fired)))
        L += ["", "per pair:"]
        for p in sorted({t["pair"] for t in fired}):
            ft = [t for t in fired if t["pair"] == p]
            pw = sum(1 for t in ft if t["status"].startswith("WIN"))
            L.append("  %-12s signals %3d  WIN %3d  LOSS %3d  %.0f%%" % (pairs.pretty(p), len(ft), pw, len(ft) - pw, 100.0 * pw / len(ft)))
    L += ["", "3) NOTES", "-" * 60,
          "- A list only uses days BEFORE the test day, so the test day can never leak into its own list.",
          "- 'too_few_valid_days' = fewer than %d%% of the lookback days had usable candles for that slot." % WO_MIN_VALID_PCT,
          "- 'below_confirmation' = enough valid days, but the match ratio was under %d%%." % st["wo_pct"]]
    bio = io.StringIO()
    wr = csv.writer(bio)
    wr.writerow(["date", "pair", "entry_time_bdt", "mtg", "lookback_wins", "lookback_valid", "match_pct", "test_day_status"])
    for t in sorted(test, key=lambda x: (x["date"], x["entry"], x["pair"])):
        wr.writerow([t["date"].isoformat(), pairs.pretty(t["pair"]), "%02d:%02d" % (t["entry"] // 60, t["entry"] % 60), t["k"], t["wins"], t["valid"], t["pct"], t["status"]])
    return ("\n".join(L) + "\n").encode("utf-8"), ("\ufeff" + bio.getvalue()).encode("utf-8")


def e15_text_wo():
    """Dashboard text of the ⚪ WHITEOUT mode (same layout as the loss mode)."""
    h = lambda x: html.escape(str(x), quote=False)
    ps = ", ".join(pairs.pretty(p) for p in E["pairs"]) or "বাছাই করোনি"
    mtg = " + ".join(MTG_LB[v] for v in sorted(E["mtg"])) or "বাছাই করোনি"
    files = " + ".join(x for x, f in (("তালিকার মেসেজ", E["show_list"]), ("CSV", E["csv"])) if f) or "শুধু রিপোর্ট"
    nd = len(test_dates())
    otc = E["mkt"] == "otc"
    ic, nm, bn = WO_MODES[E["mode"]]
    lb_txt = ("গত %d দিন (পরপর)" % E["wo_lb"]) if E["wo_strat"] == "b2b" else ("গত %d সপ্তাহের একই বার (SAME DAY)" % E["wo_lb"])
    INTRO = ("<blockquote>⚪ <b>Reference ক্যান্ডেল</b> যেদিকে গেছে, তার পরের <b>Entry ক্যান্ডেল</b> একই দিকে গেলে WIN (সবুজের পর সবুজ = BUY, লালের পর লাল = PUT)।\n\n"
             if E["mode"] == "white" else
             "<blockquote>⚫ <b>Reference ক্যান্ডেল</b> যেদিকে গেছে, তার পরের <b>Entry ক্যান্ডেল</b> উল্টোদিকে গেলে WIN (সবুজের পর লাল = PUT, লালের পর সবুজ = BUY)।\n\n")
    lines = [
        "%s <b>ইঞ্জিন ১৫ — %s ব্যাক-টেস্ট ও রিপ্লে</b>" % (ic, bn),
        "%s",
        "📖 <b>এটা কী করে</b>",
        INTRO + "প্রতিটা টেস্ট-দিনের জন্য বট:\n"
        "১️⃣ আগের দিনগুলোর ডেটা দেখে, যে স্লটে মিলের হার কনফার্মেশন %-এর সমান বা বেশি তার তালিকা বানায়\n"
        "২️⃣ ওই দিনের আসল ক্যান্ডেলে রিপ্লে চালিয়ে WIN / LOSS বের করে\n\n"
        "🔒 টেস্টের দিনের ডেটা তালিকায় ঢোকে না।</blockquote>",
        "%s",
        "⚙️ <b>টেস্ট সেটিং</b>",
        "📅 টেস্টের দিন: <b>%s%s</b>" % (h(dates_label()), (" (%d দিন)" % nd) if nd > 1 else ""),
        "⏱ টাইম ফ্রেম: <b>%d মিনিট</b>" % E["tf"],
        "🗓 লুকব্যাক: <b>%s</b> (প্রতি টেস্ট-দিনের আগের)" % h(lb_txt),
        "🎯 কনফার্মেশন: <b>%d%%</b> (valid দিনের মধ্যে)" % E["wo_pct"],
        "🔁 MTG: <b>%s</b>" % h(mtg),
        "💬 মেসেজ: <b>%s</b>" % ("সব সিগন্যাল + রেজাল্ট (লাইভের মতো)" if E["all_msgs"] else "শুধু সারাংশ"),
        "📎 সাথে পাঠাবে: <b>%s</b>" % h(files + (" + কারণ রিপোর্ট" if E["diag"] else "")),
        "💱 পেয়ার: <b>%s</b>" % h(ps),
        "%s",
        "🌍 <b>মার্কেট সেটিং</b>",
        ("🧪 মার্কেট: <b>OTC</b>\n🕛 সময়: <b>পুরো ২৪ ঘণ্টা (০০:০০ – ২৩:৫৯)</b>" if otc else
         "🟢 মার্কেট: <b>রিয়েল</b>\n🕛 সময়: <b>দুপুর ১২:০০ – ২৩:৫৯ (BDT)</b>"),
        "%s",
        "ℹ️ <i>একাধিক দিনের জন্য ✏️ তারিখ চেপে 14-18 অথবা 25-30/11 লেখো (একসাথে সর্বোচ্চ %d দিন)।</i>" % MAX_DAYS]
    bars = iter([("⬜" if E["mode"] == "white" else "⬛") * 9, "🟦" * 9, "🟧" * 9, ("⬜" if E["mode"] == "white" else "⬛") * 9])
    out = []
    for ln in lines:
        out.append(next(bars) if ln == "%s" else ln)
    if E["running"]:
        out += ["", "⏳ <b>একটা টেস্ট চলছে।</b>"]
    return "\n".join(out)


def e15_text():
    """HTML message (parse_mode HTML): bold headings/values, coloured emoji bars, quote block for the explanation."""
    if E["mode"] in WO_MODES:
        return e15_text_wo()
    h = lambda x: html.escape(str(x), quote=False)
    ps = ", ".join(pairs.pretty(p) for p in E["pairs"]) or "বাছাই করোনি"
    mtg = " + ".join(MTG_LB[v] for v in sorted(E["mtg"])) or "বাছাই করোনি"
    files = " + ".join(x for x, f in (("তালিকার মেসেজ", E["show_list"]), ("CSV", E["csv"])) if f) or "শুধু রিপোর্ট"
    nd = len(test_dates())
    otc = E["mkt"] == "otc"
    lines = [
        "🧪 <b>ইঞ্জিন ১৫ — অটো ব্যাক-টেস্ট ও রিপ্লে টেস্ট</b>",
        "%s",
        "📖 <b>এটা কী করে</b>",
        "<blockquote>ইঞ্জিন ১১-এর <b>১০০% উইনের তালিকা</b> বানানো আর /otctest-এর <b>রিপ্লে</b> — দুটো একসাথে, কপি-পেস্ট ছাড়া।\n\n"
        "প্রতিটা টেস্ট-দিনের জন্য বট:\n"
        "১️⃣ আগের দিন পর্যন্ত ডেটা দিয়ে তালিকা বানায়\n"
        "২️⃣ ওই দিনের ক্যান্ডেলে রিপ্লে চালায়\n\n"
        "🔒 টেস্টের দিনের ডেটা তালিকায় ঢোকে না, তাই আগাম ফলাফল দেখে ফেলার ফাঁকি থাকে না।</blockquote>",
        "%s",
        "⚙️ <b>টেস্ট সেটিং</b>",
        "📅 টেস্টের দিন: <b>%s%s</b>" % (h(dates_label()), (" (%d দিন)" % nd) if nd > 1 else ""),
        "⏱ টাইম ফ্রেম: <b>%d মিনিট</b>" % E["tf"],
        "🗓 ব্যাক-টেস্ট সময়কাল: <b>%s</b> (প্রতি টেস্ট-দিনের আগের দিন পর্যন্ত)" % h(months_label(E["months"])),
        "🔁 MTG: <b>%s</b>" % h(mtg),
        "📉 ব্যাক-টু-ব্যাক লস: <b>অটো</b> (সর্বনিম্ন <b>%d</b> লস থেকে; প্রতিটা স্লট নিজের লস সংখ্যায়)" % E["minn"],
        "🔢 ন্যূনতম সিগন্যাল: <b>%d</b>" % E["minsig"],
        "💬 মেসেজ: <b>%s</b>" % ("সব সিগন্যাল + রেজাল্ট (লাইভের মতো)" if E["all_msgs"] else "শুধু সারাংশ"),
        "📎 সাথে পাঠাবে: <b>%s</b>" % h(files + (" + কারণ রিপোর্ট" if E["diag"] else "")),
        "💱 পেয়ার: <b>%s</b>" % h(ps),
        "%s",
        "🌍 <b>মার্কেট সেটিং</b>",
        ("🧪 মার্কেট: <b>OTC</b>\n🕛 সময়: <b>পুরো ২৪ ঘণ্টা (০০:০০ – ২৩:৫৯)</b>" if otc else
         "🟢 মার্কেট: <b>রিয়েল</b>\n🕛 সময়: <b>দুপুর ১২:০০ – ২৩:৫৯ (BDT)</b>"),
        "%s",
        "ℹ️ <i>একাধিক দিনের জন্য ✏️ তারিখ চেপে 14-18 অথবা 14,15,16,17,18 লেখো (একসাথে সর্বোচ্চ %d দিন)।</i>" % MAX_DAYS]
    bars = iter(["🟩" * 9, "🟦" * 9, "🟧" * 9, "🟩" * 9])
    out = []
    for ln in lines:
        out.append(next(bars) if ln == "%s" else ln)
    if E["running"]:
        out += ["", "⏳ <b>একটা টেস্ট চলছে।</b>"]
    return "\n".join(out)


def e15_kb():
    if E["page"] == "pairs":
        rows, cur = [], []
        for p in pairs.plist(E["mkt"]):
            cur.append(Btn(_tick(p in E["pairs"], pairs.pretty(p)), callback_data="e15:tp:%s" % p))
            if len(cur) == 3:
                rows.append(cur)
                cur = []
        if cur:
            rows.append(cur)
        rows.append([Btn("সব পেয়ার", callback_data="e15:pall:0"), Btn("পরিষ্কার", callback_data="e15:pclr:0"), Btn("⬅️ ফিরে", callback_data="e15:pg:main")])
        return Markup(rows)
    custom = E["days"] == "custom"
    white = E["mode"] in WO_MODES
    mode_row = [Btn(_tick(E["mode"] == "loss", "🔻 লস-স্ট্রিক"), callback_data="e15:md:loss"), Btn(_tick(E["mode"] == "white", "⚪ হোয়াইট আউট"), callback_data="e15:md:white"),
                Btn(_tick(E["mode"] == "black", "⚫ ব্ল্যাক আউট"), callback_data="e15:md:black")]
    mkt_row = [Btn(_tick(E["mkt"] == v, lb), callback_data="e15:mk:%s" % v) for v, lb in (("real", "🌍 রিয়েল মার্কেট"), ("otc", "🧪 OTC মার্কেট"))]
    day_row = [Btn(_tick(E["days"] == "y", "গতকাল"), callback_data="e15:dy:y"), Btn(_tick(E["days"] == "t", "আজ"), callback_data="e15:dy:t"),
               Btn(_tick(custom, ("✏️ " + dates_label()) if custom and E["dates"] else "✏️ তারিখ"), callback_data="e15:dy:custom")]
    tf_row = ([Btn(_tick(E["tf"] == v, "%d মিনিট" % v), callback_data="e15:tf:%d" % v) for v in TF_PRESETS]
              + [Btn(_tick(E["tf"] not in TF_PRESETS, "✏️ %d মিনিট" % E["tf"] if E["tf"] not in TF_PRESETS else "✏️"), callback_data="e15:tf:custom")])
    mtg_row = [Btn(_tick(v in E["mtg"], lb), callback_data="e15:mtg:%d" % v) for v, lb in MTG_LB.items()]
    tail = [[Btn(_tick(E["show_list"], "📋 তালিকা পাঠাও"), callback_data="e15:sl:0"), Btn(_tick(E["all_msgs"], "📨 সব মেসেজ"), callback_data="e15:am:0"),
             Btn(_tick(E["csv"], "📊 CSV"), callback_data="e15:csv:0")]]
    if white:
        mid = [
            [Btn(_tick(E["wo_lb"] == v, "%d দিন" % v), callback_data="e15:lb:%d" % v) for v in WO_LB_PRESETS]
            + [Btn(_tick(E["wo_lb"] not in WO_LB_PRESETS, "✏️ %d দিন" % E["wo_lb"] if E["wo_lb"] not in WO_LB_PRESETS else "✏️"), callback_data="e15:lb:custom")],
            mtg_row,
            [Btn(_tick(E["wo_pct"] == v, "কনফা. %d%%" % v), callback_data="e15:pc:%d" % v) for v in WO_PCT_PRESETS]
            + [Btn(_tick(E["wo_pct"] not in WO_PCT_PRESETS, "✏️ %d%%" % E["wo_pct"] if E["wo_pct"] not in WO_PCT_PRESETS else "✏️"), callback_data="e15:pc:custom")],
            [Btn(_tick(E["wo_strat"] == v, lb), callback_data="e15:wst:%s" % v) for v, lb in (("sd", "SAME DAY"), ("b2b", "BACK-TO-BACK"))]]
    else:
        mid = [
            [Btn(_tick(E["months"] == v, "%dM" % v), callback_data="e15:mo:%d" % v) for v in MONTH_PRESETS]
            + [Btn(_tick(E["months"] not in MONTH_PRESETS, "✏️ " + months_label(E["months"]) if E["months"] not in MONTH_PRESETS else "✏️"), callback_data="e15:mo:custom")],
            mtg_row,
            [Btn(_tick(E["minn"] == v, "লস ≥%d" % v), callback_data="e15:n:%d" % v) for v in MINN_PRESETS]
            + [Btn(_tick(E["minn"] not in MINN_PRESETS, "✏️ লস ≥%d" % E["minn"] if E["minn"] not in MINN_PRESETS else "✏️"), callback_data="e15:n:custom")],
            [Btn(_tick(E["minsig"] == v, "সি. ≥%d" % v), callback_data="e15:ms:%d" % v) for v in MINSIG_PRESETS]
            + [Btn(_tick(E["minsig"] not in MINSIG_PRESETS, "✏️ সি. ≥%d" % E["minsig"] if E["minsig"] not in MINSIG_PRESETS else "✏️"), callback_data="e15:ms:custom")]]
    tail.append([Btn(_tick(E["diag"], "🩺 কারণ রিপোর্ট"), callback_data="e15:dg:0")])
    rows = [mode_row, mkt_row, day_row, tf_row] + mid + tail
    rows.append([Btn("💱 পেয়ার (%d)" % len(E["pairs"]), callback_data="e15:pg:pairs")])
    rows.append([Btn("⏹ বন্ধ করো", callback_data="e15:stop:0") if E["running"] else Btn("▶️ চালাও", callback_data="e15:run:0")])
    return Markup(rows)


# ---------------------------------------------------------------- 4b) 🩺 reason report (text + CSV, built from the data compute_pair collected)
BACK_WHY = {"N_LOW": "N below the minimum loss count (slot not a candidate)",
            "SIG_LOW": "fewer back-test signals than the minimum",
            "NOT_100": "back-test win ratio below 100%",
            "LISTED": "on the radar list",
            "QUAL_LOWER_MTG": "qualified, but a lower MTG level of the same minute/side is already listed"}
TEST_WHY = {"FIRED": "signal fired on the test day",
            "RUN_SHORT": "no signal: the loss run on the test day never reached the slot's own N",
            "RUN_NO_NEXT": "no signal: the run reached N but there was no next trade (end of day) or the next candle was missing",
            "NO_DATA": "no signal: no candles stored for the test day"}


def _med(v):
    v = sorted(v)
    return (v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2.0) if v else 0


def make_diag(results, st, dates, info, slots, sigs):
    """-> (txt bytes, csv bytes). The txt explains the rules, the funnel (where the slots dropped out), the test-day behaviour of the listed slots,
    data health and plain-language observations, so a person (or an AI) can see WHY there were no / few / many signals."""
    ks, minn, minsig, tf = sorted(st["mtg"]), st["minn"], st["minsig"], st["tf"]
    back = [b for r in results for b in (r.get("diag") or {}).get("back", [])]
    test = [t for r in results for t in (r.get("diag") or {}).get("test", [])]
    tkey = {(t["date"], t["pair"], t["side"], t["minute"], t["mtg"]): t for t in test}
    L = []
    A = L.append
    A("ENGINE 15 — REASON REPORT (why so few / so many / no signals)")
    A("=" * 64)
    A("Test day(s): %s | time frame: %d min | back-test period: %s | MTG: %s | min loss N: %d | min signals: %d | pairs: %d | market: %s" % (
        dates_label(dates), tf, months_label(st["months"]), _mtg_join(st), minn, minsig, len(st["pairs"]),
        "OTC (24h entries)" if any(pairs.is_otc(p) for p in st["pairs"]) else "real (entries 12:00-23:59 BDT)"))
    A("")
    A("1) HOW ENGINE 15 DECIDES (rules, so a reader can judge the numbers)")
    A("-" * 64)
    A("- For every test day D the radar list is built ONLY from candles before D (no peeking at D).")
    A("- Slot = (pair, minute-of-hour, colour). It is traded every hour of the entry window; win = the candle goes the slot's colour")
    A("  (MTG k = k more candles may win it; doji counts as a win in the signal counting, as a skip when N is measured).")
    A("- N of a slot = its LONGEST run of back-to-back losses inside one day over the back-test period. Slots with N < %d are dropped." % minn)
    A("- Signal rule: on a day, after EXACTLY N losses in a row at that slot, the NEXT hour's trade is the signal (the run restarts every day).")
    A("- A slot goes on the list only if it has >= %d back-test signals and ALL of them won (100%%)." % minsig)
    A("  Because N is the longest run ever seen, a signal after exactly N losses cannot lose inside the back-test: the 100% is built in.")
    A("  The only real test is the test day: did the slot's loss run reach its N again, and did the next trade win?")
    A("- Longer back-test period => longer worst runs => bigger N => the test day rarely reaches N => FEWER signals.")
    A("  Shorter period => smaller N, but the 100% could be luck (small sample) => MORE signals, weaker proof.")
    A("")
    # ---- funnel per test day and MTG
    A("2) FUNNEL — where the slots dropped out (per test day, per MTG level)")
    A("-" * 64)
    A("slots = pairs x %d minutes x 2 colours. Each MTG level is counted separately; a minute/colour that qualifies at several MTG levels is listed once (lowest MTG)." % (60 // tf))
    funnel_rows = []
    for d in dates:
        A("")
        A("Test day %s   (list built from the days before it; radar slots in the list: %d)" % (d.strftime("%Y-%m-%d"), slots.get(d, 0)))
        for k in ks:
            bb = [b for b in back if b["date"] == d and b["k"] == k]
            if not bb:
                A("  %s: no back-test data for this day (list could not be built)" % MTG_LB[k])
                continue
            tot = sum(b["J"] for b in bb)
            below = sum(b["below"] for b in bb)
            rows = [x for b in bb for x in b["rows"]]
            low = sum(1 for x in rows if x[2] < minsig)
            n100 = sum(1 for x in rows if x[2] >= minsig and x[3] < x[2])
            qual = sum(1 for x in rows if x[2] >= minsig and x[3] == x[2])
            funnel_rows.append((d, k, tot, below, len(rows), low, n100, qual))
            A("  %-7s total slots %d -> N<%d dropped %d -> candidates %d -> signals<%d dropped %d -> win%%<100 dropped %d -> qualified %d" % (
                MTG_LB[k], tot, minn, below, len(rows), minsig, low, n100, qual))
        tt = [t for t in test if t["date"] == d]
        if tt:
            fired = [t for t in tt if t["status"] == "FIRED"]
            A("  Test-day behaviour of the %d listed slots: fired %d | loss run never reached N %d | reached N but no next trade %d | no test-day candles %d" % (
                len(tt), len(fired), sum(1 for t in tt if t["status"] == "RUN_SHORT"), sum(1 for t in tt if t["status"] == "RUN_NO_NEXT"),
                sum(1 for t in tt if t["status"] == "NO_DATA")))
            sg = [x for x in sigs if x["date"] == d]
            A("  Signals that day: %d (win %d / loss %d)" % (len(sg), sum(1 for x in sg if x["res"] == 1), sum(1 for x in sg if x["res"] == -1)))
    A("")
    # ---- N distribution
    A("3) N DISTRIBUTION (longest one-day loss run per slot, all pairs; last test day's back-test)")
    A("-" * 64)
    last = dates[-1]
    for k in ks:
        vals = [v for b in back if b["date"] == last and b["k"] == k for v in b["nvals"]]
        if not vals:
            continue
        cnt = {}
        for v in vals:
            cnt[v] = cnt.get(v, 0) + 1
        A("  %-7s median N %.1f | max N %d | slots by N: %s" % (MTG_LB[k], _med(vals), max(vals), "  ".join("N=%d:%d" % (n_, cnt[n_]) for n_ in sorted(cnt))))
    nd_ = sorted({b["ndays"] for b in back})
    if nd_:
        A("  Back-test days actually used per list: %s (asked: %d)" % (", ".join(str(x) for x in nd_[:8]), engine3.period_days(st["months"])))
    A("")
    # ---- test-day gap
    A("4) LISTED SLOTS ON THE TEST DAY (how close did they come?)")
    A("-" * 64)
    ran = [t for t in test if t["maxrun"] is not None]
    if ran:
        short = [t for t in ran if t["status"] == "RUN_SHORT"]
        gap = {}
        for t in short:
            g = t["n"] - t["maxrun"]
            gap[min(g, 5)] = gap.get(min(g, 5), 0) + 1
        A("  listed slots with test-day candles: %d | average own N: %.1f | average longest loss run on the test day: %.1f" % (
            len(ran), sum(t["n"] for t in ran) / len(ran), sum(t["maxrun"] for t in ran) / len(ran)))
        A("  slots that fell short of N by: %s" % ("  ".join("%s loss%s short:%d" % ((str(g_) if g_ < 5 else "5+"), "" if g_ == 1 else "es", gap[g_]) for g_ in sorted(gap)) or "—"))
    else:
        A("  no listed slot was replayed (empty list or no test-day candles).")
    A("")
    # ---- per pair
    A("5) PER PAIR")
    A("-" * 64)
    A("  %-12s %7s %7s %7s %5s %5s" % ("pair", "listed", "fired", "signals", "win", "loss"))
    for r in results:
        tt = [t for t in test if t["pair"] == r["pair"]]
        sg = [x for x in sigs if x["pair"] == r["pair"]]
        A("  %-12s %7d %7d %7d %5d %5d" % (pairs.pretty(r["pair"]), len(tt), sum(1 for t in tt if t["status"] == "FIRED"), len(sg),
                                           sum(1 for x in sg if x["res"] == 1), sum(1 for x in sg if x["res"] == -1)))
    A("")
    # ---- data health
    A("6) DATA HEALTH")
    A("-" * 64)
    A("  no list could be built (not enough earlier candles): %d pair/day" % len(info["nolist"]))
    A("  test-day candles missing: %d pair/day | incomplete day (data ends before 23:00): %d pair/day | signals lost to missing candles: %d" % (
        len(info["no_data"]), len(info["partial"]), info["missing"]))
    A("")
    # ---- observations
    A("7) OBSERVATIONS (generated from the numbers above)")
    A("-" * 64)
    obs = []
    listed_total = sum(slots.get(d, 0) for d in dates)
    n_sig = len(sigs)
    if not funnel_rows:
        obs.append("No list could be built at all: the earlier candles are missing or too few (see section 6).")
    elif listed_total == 0:
        tot = sum(f[2] for f in funnel_rows)
        steps = [("slot N below the minimum (%d)" % minn, sum(f[3] for f in funnel_rows)), ("fewer than %d back-test signals" % minsig, sum(f[5] for f in funnel_rows)),
                 ("back-test win ratio below 100%", sum(f[6] for f in funnel_rows))]
        top = max(steps, key=lambda x: x[1])
        obs.append("The list is EMPTY. Biggest drop: %s (%d of %d slot-checks). Slots with a big enough N (candidates): %d." % (top[0], top[1], tot, sum(f[4] for f in funnel_rows)))
    else:
        short_n = sum(1 for t in test if t["status"] == "RUN_SHORT")
        if n_sig == 0:
            obs.append("The list had %d slot(s) but NOTHING fired on the test day: %d of %d replayed slots never reached their own N loss run." % (
                listed_total, short_n, len(ran)))
            if ran:
                obs.append("Average own N is %.1f while the average longest run on the test day is only %.1f." % (
                    sum(t["n"] for t in ran) / len(ran), sum(t["maxrun"] for t in ran) / len(ran)))
        else:
            obs.append("%d signal(s) from %d listed slot(s) (%.2f per listed slot). Win %d / loss %d." % (
                n_sig, listed_total, n_sig / float(listed_total), sum(1 for x in sigs if x["res"] == 1), sum(1 for x in sigs if x["res"] == -1)))
        meds = [_med([v for b in back if b["date"] == last and b["k"] == k for v in b["nvals"]]) for k in ks]
        if meds and max(meds) >= 5:
            obs.append("Median N is high (%.1f). The period (%s) is long, so worst runs are long and a slot needs that many losses in ONE day again. A shorter period lowers N and gives more signals, but the 100%% proof becomes weaker." % (max(meds), months_label(st["months"])))
        if minsig >= 5 and funnel_rows and sum(f[5] for f in funnel_rows) > sum(f[7] for f in funnel_rows):
            obs.append("Many candidates are dropped for having fewer than %d back-test signals. Lowering the minimum signals gives more slots (and more luck-driven ones)." % minsig)
    if n_sig:
        obs.append("Reminder: the back-test 100% is built in (N = longest run). Judge only by the test-day result. Compare with the coin-flip baseline: non-MTG 50%, MTG1 75%, MTG2 87.5%.")
    if info["no_data"] or info["partial"] or info["nolist"]:
        obs.append("Data problems exist (section 6); they can remove signals without any strategy reason.")
    for o in obs:
        A("  * " + o)
    A("")
    A("8) STATUS LEGEND (used in the CSV)")
    A("-" * 64)
    for k_, v_ in list(BACK_WHY.items()) + list(TEST_WHY.items()):
        A("  %-15s %s" % (k_, v_))
    A("")
    A("QUESTION TEMPLATE FOR AN AI: \"Here is an Engine 15 reason report. Explain in simple words why there were so few / no / too many signals, which setting")
    A("(period, time frame, MTG, minimum N, minimum signals) most likely caused it, and what to change to get more or fewer signals.\"")
    txt = "\n".join(L).encode("utf-8")
    # ---- CSV
    bio = io.StringIO()
    w = csv.writer(bio)
    w.writerow(["test_date", "pair", "mtg", "side", "minute", "own_N", "backtest_signals", "backtest_wins", "backtest_status", "test_max_loss_run",
                "test_signals", "test_wins", "test_losses", "test_status"])
    listed_keys = set()
    for b in sorted(back, key=lambda x: (x["date"], x["k"], x["pair"], x["side"])):
        for minute, n_, sg_, wn_ in sorted(b["rows"]):
            key = (b["date"], b["pair"], b["side"], minute)
            if sg_ < minsig:
                why = "SIG_LOW"
            elif wn_ < sg_:
                why = "NOT_100"
            elif key in listed_keys:
                why = "QUAL_LOWER_MTG"
            else:
                why = "LISTED"
                listed_keys.add(key)
            t = tkey.get((b["date"], b["pair"], b["side"], minute, b["k"])) if why == "LISTED" else None
            w.writerow([b["date"].isoformat(), pairs.pretty(b["pair"]), MTG_LB[b["k"]], "UP" if b["side"] == "G" else "DOWN", ":%02d" % minute, n_, sg_, wn_, why,
                        "" if not t or t["maxrun"] is None else t["maxrun"], "" if not t else t["fired"], "" if not t else t["win"], "" if not t else t["loss"],
                        "" if not t else t["status"]])
    return txt, bio.getvalue().encode("utf-8-sig")


# ---------------------------------------------------------------- 5) the job
async def _job(chat_id, st, dates):
    send = D["send"]
    E["running"], E["stop"] = True, False
    kb_stop = Markup([[Btn("⏹ বন্ধ করো", callback_data="e15:stop:0")]])
    prog = None
    loads = {}
    white = st.get("mode") in WO_MODES
    try:
        prog = await send(chat_id, "⏳ ইঞ্জিন ১৫: %s — তালিকা বানাচ্ছি ও রিপ্লে করছি…" % dates_label(dates), reply_markup=kb_stop)
        results = []
        async with D["lock"]:
            plist = list(st["pairs"])
            PRE = 3                                                 # DB loads run ahead (3 databases) while the CPU part of the current pair runs
            loads = {}
            for j in range(min(PRE, len(plist))):
                loads[j] = asyncio.create_task(asyncio.to_thread(load_pair_wo if white else load_pair, plist[j], dates, st))
            for i, p in enumerate(plist):
                if E["stop"]:
                    break
                data = await loads.pop(i)
                nxt = i + PRE
                if nxt < len(plist):
                    loads[nxt] = asyncio.create_task(asyncio.to_thread(load_pair_wo if white else load_pair, plist[nxt], dates, st))
                results.append(await asyncio.to_thread(compute_pair_wo if white else compute_pair, p, dates, st, data))
                if prog:
                    try:
                        await prog.edit_text("⏳ ইঞ্জিন ১৫: %d/%d পেয়ার শেষ" % (i + 1, len(st["pairs"])), reply_markup=kb_stop)
                    except Exception:  # noqa
                        pass
        for t_ in list(loads.values()):
            t_.cancel()
        if E["stop"]:
            return await send(chat_id, "⏹ ইঞ্জিন ১৫ বন্ধ করা হয়েছে।")
        sigs = sorted((s for r in results for s in r["sigs"]), key=lambda x: (x["ts"], x["pair"], x["side"]))
        info = dict(nolist=[(r["pair"], d) for r in results for d in dates if r["lists"].get(d) is None],
                    no_data=[(r["pair"], d) for r in results for d in r["no_data"]],
                    partial=[(r["pair"], d, h) for r in results for d, h in r["partial"]],
                    missing=sum(r["missing"] for r in results))
        slots = {d: sum(len(r["lists"][d]["rules"]) for r in results if r["lists"].get(d)) for d in dates}
        if st["show_list"]:
            for d in dates:
                for t in (list_texts_wo if white else list_texts)(d, results, st):
                    await send(chat_id, t[:4000])
        if st["all_msgs"] and sigs:
            tally, last_day = {}, None
            for s in sigs:
                if E["stop"]:
                    await send(chat_id, "⏹ বন্ধ করা হয়েছে।")
                    break
                if s["date"] != last_day:
                    last_day = s["date"]
                    await send(chat_id, "━━━━━━━━━━━━\n📅 %s-এর রিপ্লে শুরু" % s["date"].strftime("%d %b %Y"))
                    await asyncio.sleep(1.1)
                await send(chat_id, (fmt_signal_wo if white else fmt_signal)(s, st))
                await asyncio.sleep(1.1)
                t = tally.setdefault(s["date"], [0, 0])
                t[0 if s["res"] == 1 else 1] += 1
                await send(chat_id, fmt_result(s, t))
                await asyncio.sleep(1.1)
        texts = summary_texts(sigs, info, st, dates, slots)
        has_otc = any(pairs.is_otc(s["pair"]) for s in sigs)
        if has_otc:
            LAST[chat_id] = dict(sigs=sigs, st=st)                  # kept (memory only) for the "OTC বাগ চেকার" button below
        for i_, t in enumerate(texts):
            kb_chk = CHECK_KB if (has_otc and i_ == len(texts) - 1) else None
            await send(chat_id, t, parse_mode="HTML", **({"reply_markup": kb_chk} if kb_chk else {}))
        if sigs and st["csv"]:
            bio = io.BytesIO((make_csv_wo if white else make_csv)(sigs))
            bio.name = "engine15_%s.csv" % dt.datetime.now(BDT).strftime("%Y%m%d_%H%M")
            try:
                await D["bot"]().send_document(chat_id, bio, caption="প্রতিটা সিগন্যালের তারিখ, সময় ও রেজাল্ট")
            except Exception:  # noqa
                log.exception("engine15 csv failed")
        if st.get("diag"):                                          # 🩺 reason report (ticked on the button panel)
            try:
                dtxt, dcsv = await asyncio.to_thread(make_diag_wo if white else make_diag, results, st, dates, info, slots, sigs)
                stamp = dt.datetime.now(BDT).strftime("%Y%m%d_%H%M")
                b1, b2 = io.BytesIO(dtxt), io.BytesIO(dcsv)
                b1.name, b2.name = "engine15_reason_report_%s.txt" % stamp, "engine15_reason_slots_%s.csv" % stamp
                await D["bot"]().send_document(chat_id, b1, caption="🩺 কারণ রিপোর্ট — কেন সিগন্যাল কম/বেশি/নেই (এই ফাইলটা যেকোনো AI-কে দিলে ব্যাখ্যা করে দেবে)")
                await D["bot"]().send_document(chat_id, b2, caption="🩺 প্রতিটা স্লটের কারণ (CSV)")
            except Exception:  # noqa
                log.exception("engine15 reason report failed")
                await send(chat_id, "⚠️ কারণ রিপোর্ট বানাতে সমস্যা হয়েছে (বাকি রিপোর্ট ঠিক আছে)।")
        if prog:
            try:
                await prog.delete()
            except Exception:  # noqa
                pass
    except Exception as e:  # noqa
        log.exception("engine15 failed")
        await send(chat_id, "❌ ইঞ্জিন ১৫ হয়নি: %s" % e)
    finally:
        E["running"] = False


# ---------------------------------------------------------------- 5b) hand the result over to /bugotcchecker (payout check)
LAST = {}                                                          # chat_id -> dict(sigs, st) of the last finished OTC run (memory only)
CHECK_KB = Markup([[Btn("🔍 OTC বাগ চেকারে চেক করো", callback_data="e15:chk:0")]])


def checker_pd(sigs, st):
    """Engine 15 signals -> the SAME structure that bugotc.parse_days() builds from a forwarded day list
    (segs = [[date, [items]], ...]; item = dict(tf, pair, E = minute of day BDT, side BUY|PUT, key)). Real-market pairs are skipped (payout exists for OTC only)."""
    segs, seen, sk_pair = [], set(), 0
    for s in sorted(sigs, key=lambda x: (x["date"], x["hour"], x["minute"], x["pair"])):
        if not pairs.is_otc(s["pair"]):
            sk_pair += 1
            continue
        side = "BUY" if s["side"] == "G" else "PUT"
        key = (st["tf"], s["pair"], s["hour"] * 60 + s["minute"], side)
        if (s["date"], key) in seen:
            continue
        seen.add((s["date"], key))
        if not segs or segs[-1][0] != s["date"]:
            segs.append([s["date"], []])
        segs[-1][1].append(dict(tf=st["tf"], pair=s["pair"], E=key[2], side=side, key=key))
    return dict(segs=segs, skipped_pair=sk_pair, skipped_side=0)


async def _to_checker(q):
    """'OTC বাগ চেকারে চেক করো' button: puts this run's signals into /bugotcchecker exactly like forwarded lists, then shows its own
    settings panel (MTG / payout % / view buttons) and its '✅ শেষ — হিসাব করো' button. bugotc.py itself is not changed."""
    chat_id = q.message.chat_id
    last = LAST.get(chat_id)
    if not last:
        return await q.answer("আগে ইঞ্জিন ১৫ চালাও (OTC মার্কেটে)। বট রিস্টার্ট হলে আবার চালাতে হবে।", show_alert=True)
    try:
        import bugotc
        if not bugotc.D:
            raise RuntimeError("bugotc চালু নেই")
    except Exception:  # noqa
        return await q.answer("বাগ OTC চেকার (bugotc.py) এই বটে নেই।", show_alert=True)
    pd = checker_pd(last["sigs"], last["st"])
    n_items = sum(len(it) for _d, it in pd["segs"])
    if not n_items:
        return await q.answer("চেক করার মতো OTC সিগন্যাল নেই।", show_alert=True)
    await q.answer()
    S = bugotc.S
    S["armed"], S["armed_at"], S["wait"] = True, time.time(), False
    S["buf"] = [pd]                                                # only this run's signals are waiting to be checked
    S["gen"] += 1
    S["mtg"] = min(3, max(last["st"].get("mtg") or [1]))            # starts at the MTG level of this run (changeable on the panel)
    await D["send"](chat_id, bugotc.text_main(), reply_markup=bugotc.kb_main(), parse_mode="HTML")
    await bugotc._show_prompt(S["gen"], chat_id)                   # the usual "জমা হয়েছে ... ✅ হ্যাঁ, শেষ — হিসাব করো" message


# ---------------------------------------------------------------- 6) Telegram glue
async def cmd_engine15(update, ctx):
    if not D["allowed"](update):
        return await D["deny"](update)
    only = [p for p in (pairs.norm(t) for a in (ctx.args or []) for t in a.replace(",", " ").split()) if p]
    if only:
        E["pairs"] = list(dict.fromkeys(only))
        E["mkt"] = "otc" if pairs.is_otc(only[0]) else "real"
    E["page"], E["wait"] = "main", False
    await update.effective_message.reply_text(e15_text(), reply_markup=e15_kb(), parse_mode="HTML")


def _ask(key):
    return {"tf": "✏️ টাইম ফ্রেম কত মিনিট চাও লেখো (যেমন: 2, 3, 4, 5, 10, 15)।\nসংখ্যাটা ৬০-কে ভাগ করতে পারে এমন হতে হবে।",
            "months": "✏️ কত দিনের ব্যাক-টেস্ট চাও লেখো:\n• মাস: 7 অথবা 7M\n• দিন: 45D\n• বছর: 1Y\n(সর্বোচ্চ %d দিন)" % E3_MAX_DAYS,
            "minsig": "✏️ রাডারে ঢুকতে একটা মিনিটে কমপক্ষে কয়টা সিগন্যাল লাগবে লেখো (১ থেকে ৫০)।",
            "nloss": "✏️ সবচেয়ে কম কত লসের পর থেকে মিনিট ধরবে লেখো (১ থেকে ২০)।\nযেমন 3 লিখলে ১-২ লসের মিনিট বাদ যাবে, ৩ ও তার বেশি অটো ধরা হবে।",
            "wlb": "✏️ গত কত দিনের ডেটা দেখে তালিকা বানাবে লেখো (১ থেকে ৬০)।\nযেমন 7 লিখলে BACK-TO-BACK-এ আগের ৭ দিন, SAME DAY-তে আগের ৭ সপ্তাহের একই বার।",
            "wpct": "✏️ কনফার্মেশন % লেখো (১ থেকে ১০০)।\nযেমন 100 = আগের সব valid দিনে মিলতে হবে, 80 = ৮০% দিনে মিললেই চলবে।",
            "dates": "📅 কোন কোন দিন টেস্ট করবে লেখো:\n• একটা দিন: 14\n• থেকে-পর্যন্ত: 14-18 (১৪ থেকে ১৮ তারিখ সবগুলো)\n• আলাদা আলাদা: 14,15,16,17,18 (কমা বা স্পেস দিয়ে)\n• অন্য মাস: 14/10 অথবা 2026-10-14\n• অন্য মাসের একাধিক দিন: 25-30/11 (নভেম্বরের ২৫ থেকে ৩০) অথবা 25,26,27/11\n(আজ বা আগের তারিখ; একসাথে সর্বোচ্চ %d দিন)" % MAX_DAYS}[key]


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
    if key == "chk":
        return await _to_checker(q)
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
        if E["days"] == "custom" and not E["dates"]:
            return await q.answer("✏️ তারিখ বাছা আছে কিন্তু তারিখ লেখোনি। ✏️ চেপে লেখো, নয়তো গতকাল/আজ বাছো।", show_alert=True)
        dates = test_dates()
        today = dt.datetime.now(BDT).date()
        if any(d > today for d in dates):
            return await q.answer("ভবিষ্যতের তারিখ। আজ বা আগের তারিখ দাও।", show_alert=True)
        if len(dates) > MAX_DAYS:
            return await q.answer("একসাথে সর্বোচ্চ %d দিন। কম দিন দাও।" % MAX_DAYS, show_alert=True)
        if D["lock"].locked():
            return await q.answer("একটা স্ক্যান চলছে, শেষ হলে চাপো।", show_alert=True)
        await q.answer("শুরু হচ্ছে…")
        st = dict(E)
        st["mtg"], st["pairs"] = sorted(E["mtg"]), list(E["pairs"])
        E["wait"] = False
        ctx.application.bot_data["engine15_job"] = asyncio.create_task(_job(q.message.chat_id, st, dates))
        return
    await q.answer()
    if key == "mk":
        E["mkt"] = "otc" if val == "otc" else "real"
        E["pairs"] = []
        E["page"] = "main"
        E["wait"] = False
    elif key == "pg":
        E["page"] = val
    elif key == "dy" and val == "custom":
        E["days"], E["wait"], E["wait_at"] = "custom", "dates", time.time()
        await tidy.ask(q, E, _ask("dates"))
        try:
            await q.edit_message_text(e15_text(), reply_markup=e15_kb(), parse_mode="HTML")
        except BadRequest:
            pass
        return
    elif key == "dy":
        E["days"], E["wait"] = val, False
    elif key in ("tf", "mo", "ms", "n", "lb", "pc") and val == "custom":
        E["wait"], E["wait_at"] = {"tf": "tf", "mo": "months", "ms": "minsig", "n": "nloss", "lb": "wlb", "pc": "wpct"}[key], time.time()
        await tidy.ask(q, E, _ask(E["wait"]))
        return
    elif key == "md":
        E["mode"], E["wait"] = (val if val in ("white", "black") else "loss"), False
    elif key == "lb":
        E["wait"], E["wo_lb"] = False, int(val)
    elif key == "pc":
        E["wait"], E["wo_pct"] = False, int(val)
    elif key == "wst":
        E["wo_strat"] = "sd" if val == "sd" else "b2b"
    elif key == "tf":
        E["wait"], E["tf"] = False, int(val)
    elif key == "mo":
        E["wait"], E["months"] = False, int(val)
    elif key == "ms":
        E["wait"], E["minsig"] = False, int(val)
    elif key == "n":
        E["wait"], E["minn"] = False, int(val)
    elif key == "mtg":
        v = int(val)
        E["mtg"] = [x for x in E["mtg"] if x != v] if v in E["mtg"] else sorted(E["mtg"] + [v])
    elif key == "sl":
        E["show_list"] = not E["show_list"]
    elif key == "am":
        E["all_msgs"] = not E["all_msgs"]
    elif key == "csv":
        E["csv"] = not E["csv"]
    elif key == "dg":
        E["diag"] = not E["diag"]
    elif key == "tp":
        E["pairs"] = [p for p in E["pairs"] if p != val] if val in E["pairs"] else E["pairs"] + [val]
    elif key == "pall":
        E["pairs"] = list(pairs.plist(E["mkt"]))
    elif key == "pclr":
        E["pairs"] = []
    try:
        await q.edit_message_text(e15_text(), reply_markup=e15_kb(), parse_mode="HTML")
    except BadRequest:
        pass


async def on_text(update, ctx):
    """Group -2 handler: eats a message only while a ✏️ prompt of /engine15 waits for its answer, otherwise lets everything else run."""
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
    if w == "dates":
        ds = parse_dates(txt, dt.datetime.now(BDT).date())
        if not ds:
            await tidy.err(msg, E, "তারিখ বুঝিনি। এভাবে লেখো: 17 / 17,18,19 / 17-19 / 17/11 / 25-30/11 / 2026-11-17 / গতকাল")
            raise ApplicationHandlerStop
        if any(d > dt.datetime.now(BDT).date() for d in ds):
            await tidy.err(msg, E, "ভবিষ্যতের তারিখ দিয়েছ। আজ বা আগের তারিখ দাও।")
            raise ApplicationHandlerStop
        if len(ds) > MAX_DAYS:
            await tidy.err(msg, E, "একসাথে সর্বোচ্চ %d দিন। কম দিন দাও।" % MAX_DAYS)
            raise ApplicationHandlerStop
        E["dates"], E["days"] = [d.isoformat() for d in ds], "custom"
    elif w == "tf":
        t = txt.lower().replace("মিনিট", "").replace("min", "").replace("m", "").strip()
        if not t.isdigit() or not (1 <= int(t) <= 30) or 60 % int(t):
            await tidy.err(msg, E, "বুঝিনি। এমন একটা সংখ্যা লেখো যেটা ৬০-কে ভাগ করে: 1, 2, 3, 4, 5, 6, 10, 12, 15, 20, 30")
            raise ApplicationHandlerStop
        E["tf"] = int(t)
    elif w == "minsig":
        if not txt.isdigit() or not (1 <= int(txt) <= 50):
            await tidy.err(msg, E, "বুঝিনি। ১ থেকে ৫০-এর মধ্যে একটা সংখ্যা লেখো।")
            raise ApplicationHandlerStop
        E["minsig"] = int(txt)
    elif w == "wlb":
        if not txt.isdigit() or not (1 <= int(txt) <= 60):
            await tidy.err(msg, E, "বুঝিনি। ১ থেকে ৬০-এর মধ্যে একটা সংখ্যা লেখো (যেমন: 7)।")
            raise ApplicationHandlerStop
        E["wo_lb"] = int(txt)
    elif w == "wpct":
        t = txt.replace("%", "").strip()
        if not t.isdigit() or not (1 <= int(t) <= 100):
            await tidy.err(msg, E, "বুঝিনি। ১ থেকে ১০০-এর মধ্যে একটা সংখ্যা লেখো (যেমন: 100)।")
            raise ApplicationHandlerStop
        E["wo_pct"] = int(t)
    elif w == "nloss":
        t = txt.lower().replace("লস", "").replace("loss", "").strip()
        if not t.isdigit() or not (1 <= int(t) <= 20):
            await tidy.err(msg, E, "বুঝিনি। ১ থেকে ২০-এর মধ্যে একটা সংখ্যা লেখো (যেমন: 7)।")
            raise ApplicationHandlerStop
        E["minn"] = int(t)
    else:
        months = parse_period(txt)
        if months is None:
            await tidy.err(msg, E, "বুঝিনি। এভাবে লেখো: 7 / 7M / 45D / 1Y (১–%d দিনের মধ্যে)" % E3_MAX_DAYS)
            raise ApplicationHandlerStop
        E["months"] = months
    E["wait"], E["page"] = False, "main"
    await tidy.finish(msg, E, e15_text(), e15_kb(), "HTML")
    raise ApplicationHandlerStop


async def _clear_wait(update, ctx):
    """Another engine's command / button was used: forget a pending ✏️ prompt of /engine15 (does not stop the other handler)."""
    E["wait"] = False
    await tidy.drop(ctx.bot, E)


def register(app, send, allowed, deny, lock, bot_getter):
    """Called once from bot.py main(): own command (/engine15), callbacks and text handler — nothing existing is changed."""
    D.update(send=send, allowed=allowed, deny=deny, lock=lock, bot=bot_getter)
    app.add_handler(CommandHandler("engine15", cmd_engine15))
    app.add_handler(CallbackQueryHandler(on_cb, pattern=r"^e15:"))
    # Own handler groups (-12 / -13): python-telegram-bot runs only ONE handler per group, so sharing -6 / -7 with Engine 14 meant
    # Engine 14's text handler ran first and Engine 15's on_text never got the typed answer (date / minutes / loss number).
    app.add_handler(CommandHandler(["engine3", "engine4", "engine6", "engine8", "engine9", "engine10", "engine11", "engine12", "engine13", "engine14", "otctest", "realtest"], _clear_wait), group=-12)
    app.add_handler(CallbackQueryHandler(_clear_wait, pattern=r"^(e3|e4|e6|e8|e9|e10|e11|e12|e13|e14|ot|rt):"), group=-12)
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text), group=-13)


COMMAND = BotCommand("engine15", "ইঞ্জিন ১৫: অটো ব্যাক-টেস্ট + রিপ্লে টেস্ট (কপি-পেস্ট ছাড়া)")
