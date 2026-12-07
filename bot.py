"""Bug Signal Engine — separate Telegram bot. Reads candles from the live bot's Neon databases (read-only), finds
time-slot "bug" patterns, saves them in its own results database and (optionally) sends live alerts."""
import asyncio
import csv
import datetime as dt
import io
import json
import logging
import os
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading

from telegram import BotCommand, InlineKeyboardButton as Btn, InlineKeyboardMarkup as Markup, Update
from telegram.error import BadRequest, RetryAfter
from telegram.ext import Application, CallbackQueryHandler, CommandHandler, ContextTypes, MessageHandler, filters

import engine
import engine2
import live
import oanda
import pairs
import tidy
import style
import resultsdb as rdb
import source
import importlib


def _opt(name):
    """Optional engine module. Every engine file is self-contained: delete engineN.py (or radar.py ...) from GitHub and only
    that engine's command disappears - the bot and all other engines keep working."""
    try:
        return importlib.import_module(name)
    except Exception as e:  # noqa
        logging.getLogger("bot").warning("module %s not loaded (%s) -> its command is OFF", name, e)
        return None


engine3 = _opt("engine3")        # /engine3
engine4 = _opt("engine4")        # /engine4
engine6 = _opt("engine6")        # /engine6
engine8 = _opt("engine8")        # /engine8
engine9 = _opt("engine9")        # /engine9
radar = _opt("radar")            # /engine10 (own report code embedded: radar.radar_report)
radar11 = _opt("radar11")        # /engine11 (own report code embedded: radar11.radar_report11)
otctest = _opt("otctest")        # /otctest, /realtest
engine12 = _opt("engine12")      # /engine12 (own file: engine11 back-test + otctest replay in one go)
engine13 = _opt("engine13")      # /engine13 (own file: engine12 + EMA trend filter, walk-forward)
engine14 = _opt("engine14")      # /engine14 (own file: fast independent copy of engine12)
engine15 = _opt("engine15")      # /engine15 (own file: copy of engine14, minutes = every minute whose B2B equals N)
engine16 = _opt("engine16")      # /engine16 (own file: chart logics as number rules, back-tested on the stored candles)
engine17 = _opt("engine17")      # /engine17 (own file: auto signal radar = engine 10 with the back-to-back loss count N chosen automatically per slot)
engine19 = _opt("engine19")      # /engine19 (own file: engine 15 + several time frames at once, e.g. 5,15,30)
engine18 = _opt("engine18")      # /engine18 (own file: engine 15 with the WHITEOUT rule of the OTC bot instead of the FUTURE colour rule)
bugotc = _opt("bugotc")          # /bugotcchecker (own file: forwarded day list -> payout % + result, Quantex style)
mtgshift = _opt("mtgshift")      # /mtgshift (own file: forwarded day list, first candle skipped -> result from the next candle)
trendfilter = _opt("trendfilter")  # /trendfilter (own file: forwarded day list filtered by the minor trend, before/after win rate)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("bugbot")
logging.getLogger("httpx").setLevel(logging.WARNING)       # httpx INFO lines contain the full bot token
logging.getLogger("httpcore").setLevel(logging.WARNING)

BOT_TOKEN = os.environ["BOT_TOKEN"]
ALLOWED = {int(x) for x in os.environ.get("ALLOWED_USER_IDS", "").replace(" ", "").split(",") if x}
LIVE_CHAT_ID = os.environ.get("LIVE_CHAT_ID", "").strip()        # optional: channel/group id for alerts (else the chat where you press "চালু")


def _f(name, default):
    return float(os.environ.get(name, default))


PARAMS = dict(min_wr=_f("MIN_WR", "0.80"), min_edge=_f("MIN_EDGE", "0.03"), z=_f("SCAN_Z", "3.5"),
              min_n=int(_f("MIN_N", "100")), min_n_cond=int(_f("MIN_N_COND", "30")),
              min_test_n=int(_f("MIN_TEST_N", "25")), min_test_n_cond=int(_f("MIN_TEST_N_COND", "8")),
              split=_f("SPLIT", "0.6667"))
SCAN_DAYS = int(_f("SCAN_DAYS", "400"))
MAX_KEEP = int(_f("MAX_KEEP", "3000"))
AUTO_SCAN_HOURS = _f("AUTO_SCAN_HOURS", "24")
# Auto scan is OFF by default. Only runs if AUTO_SCAN=on is set in the environment.
AUTO_SCAN = os.environ.get("AUTO_SCAN", "off").strip().lower() in ("on", "1", "true", "yes")
WINDOWS = engine.WINDOWS_DEFAULT
if os.environ.get("WINDOWS", "").strip():
    try:
        WINDOWS = [tuple(int(x) for x in w.split("-")) for w in os.environ["WINDOWS"].split(",")]
        assert all(0 <= a < b <= 24 for a, b in WINDOWS)
    except Exception:  # noqa
        log.error("WINDOWS format wrong (use 0-24,12-24), using default")
        WINDOWS = engine.WINDOWS_DEFAULT

APP = None
class _TrackedLock(asyncio.Lock):
    """Exactly asyncio.Lock, only it remembers which task holds it (so /stop can find what is running)."""
    holder = None

    async def acquire(self):
        ok = await super().acquire()
        self.holder = asyncio.current_task()
        return ok

    def release(self):
        self.holder = None
        super().release()


SCAN_LOCK = _TrackedLock()
SCAN = {"text": "এখনো স্ক্যান চলেনি", "at": 0.0}


def allowed(update):
    u = update.effective_user
    return bool(u and u.id in ALLOWED)


async def deny(update):
    uid = update.effective_user.id if update.effective_user else "?"
    await update.effective_message.reply_text("এই বট ব্যক্তিগত। তোমার Telegram ID: %s (ALLOWED_USER_IDS-এ বসাও)" % uid)


_SEND_GAP = 1.1                  # Telegram allows about 1 message per second into one chat
_send_lock = asyncio.Lock()
_send_last = {}


async def send(chat, text, **kw):
    for _ in range(4):
        try:
            async with _send_lock:      # paced: never faster than one message per _SEND_GAP seconds per chat
                wait = _send_last.get(chat, 0.0) + _SEND_GAP - time.monotonic()
                if wait > 0:
                    await asyncio.sleep(wait)
                try:
                    return await APP.bot.send_message(chat, text, **kw)
                finally:
                    _send_last[chat] = time.monotonic()
        except RetryAfter as e:
            await asyncio.sleep(float(e.retry_after) + 1)
        except Exception:  # noqa
            log.exception("send failed")
            return None


async def on_error(update, ctx):
    """Global error handler: Telegram flood control (RetryAfter) is just logged short, other errors get a traceback."""
    err = ctx.error
    if isinstance(err, RetryAfter):
        log.warning("Telegram flood control: retry in %s s", err.retry_after)
        return
    log.error("unhandled error", exc_info=err)


def chunks(text, n=3900):
    out, cur = [], ""
    for line in text.split("\n"):
        if len(cur) + len(line) + 1 > n:
            out.append(cur)
            cur = ""
        cur += line + "\n"
    if cur.strip():
        out.append(cur)
    return out


# ---------------------------------------------------------------- formatting
def pct(w, n):
    return "%d%%" % round(100.0 * w / n) if n else "—"


def fmt_rule(i, r):
    cond = "সরাসরি" if r["nloss"] == 0 else "%d লসের পর" % r["nloss"]
    mtg = "No-MTG" if r["mtg"] == 0 else "MTG%d" % r["mtg"]
    flag = "✅" if r["robust"] else "⚠️"
    return ("%s%d. %s | :%02d %s | %02d–%02d | %s | %s\n"
            "    %s (%d/%d) • টেস্ট %s (%d) • সর্বোচ্চ ব্যাক-টু-ব্যাক লস %d" % (
                flag, i, pairs.pretty(r["pair"]), r["minute"], r["side"], r["hs"], r["he"], mtg, cond,
                pct(r["w"], r["n"]), r["w"], r["n"], pct(r["wte"], r["nte"]), r["nte"], r["maxl"]))


LEGEND = ("✅ = টেস্ট পিরিয়ডেও টিকেছে • ⚠️ = শুধু আগের ডেটায় ভালো\n"
          "সময় UTC+6 • :৪৫ মানে প্রতি ঘণ্টার ৪৫ মিনিটের ক্যান্ডেল • 12–24 = দুপুর ১২টা থেকে রাত ১২টা")


def _head_cmds_all():
    return ("/others — অন্যান্য কমান্ড বাটন আকারে (লাইভ, স্ট্যাটাস, ডেটা, চেক, ইঞ্জিন ৩, ৪, ৯, ১০, ১১, ১২, ১৩)\n/engine6 — ইঞ্জিন ৬ (ইঞ্জিন ৩-এর মতো, কিন্তু গ্রিন/রেড আলাদা চার্ট, একদিনের কম B2B লস আগে)\n/engine8 — ইঞ্জিন ৮ (ইঞ্জিন ৬-এর হিসাব, শুধু টেক্সট: গ্রিন/রেডের সর্বনিম্ন B2B লসের মিনিটগুলো)\n/engine14 — ইঞ্জিন ১৪ (ইঞ্জিন ১২-এর দ্রুত স্বাধীন কপি: একই ফলাফল, কম সময়ে)\n/engine15 — ইঞ্জিন ১৫ (ইঞ্জিন ১৪-এর স্বাধীন কপি, তবে মিনিট বাছাই: যে মিনিটের B2B লস ঠিক N সবগুলো)\n/engine16 — ইঞ্জিন ১৬ (চার্টের লজিক সংখ্যার নিয়মে: ক্লান্তি / ফেক-ব্রেক / বিশ্রাম — পুরনো ক্যান্ডেলে ট্রেড, উইন, লস, অ্যাকুরেসি)\n/engine17 — ইঞ্জিন ১৭ (ইঞ্জিন ১০-এর মতো লাইভ রাডার, কিন্তু পরপর কয় লসের পর সিগন্যাল সেটা প্রতিটা স্লটের জন্য অটো)\n/engine18 — ইঞ্জিন ১৮ (ইঞ্জিন ১৫-এর মতো ১০০% তালিকা + রিপ্লে, কিন্তু ফিউচারের বদলে Whiteout সিগন্যাল: রেফারেন্স ক্যান্ডেলের পরের ক্যান্ডেল একই রঙে গেলে উইন)\n/engine19 — ইঞ্জিন ১৯ (ইঞ্জিন ১৫-এর হুবহু কপি, তবে একসাথে একাধিক টাইম ফ্রেম: ✏️ চেপে 5,15,30 লিখলে তিনটার আলাদা রিপোর্ট)\n/bugotcchecker — বাগ OTC চেকার (ইঞ্জিনের দিনের লিস্ট ফরওয়ার্ড করলে প্রতিটা সিগন্যালের পেআউট % ও রেজাল্ট, কম পেআউটে শুধু পার্সেন্ট)\n/mtgshift — MTG শিফট (লিস্ট ফরওয়ার্ড করলে প্রথম ক্যান্ডেল বাদ, পরের ক্যান্ডেল থেকে ঢুকলে নন-MTG/MTG1 রেজাল্ট)\n/trendfilter — ট্রেন্ড ফিল্টার (ইঞ্জিনের লিস্ট পেস্ট করলে ট্রেন্ডের পক্ষে/বিপক্ষে ছেঁকে বিফোর-আফটার উইন রেট)\n/db — ডাটাবেজ সাইজ + কত দিনের ডেটা জমা (রিয়েল ও OTC)\n/otctest — OTC তালিকা পেস্ট করে কোনো দিনের রিপ্লে টেস্ট\n/realtest — রিয়েল তালিকা পেস্ট করে কোনো দিনের রিপ্লে টেস্ট\n/stop — চলতে থাকা সব স্ক্যান/ইঞ্জিন থামিয়ে দেয়\n/id — আমার Telegram ID")


def head_cmds():
    """Command list for /start, without the lines of engines whose file is not there."""
    mods = {"engine3": engine3, "engine4": engine4, "engine6": engine6, "engine8": engine8, "engine9": engine9,
            "engine10": radar, "engine11": radar11, "engine12": engine12, "engine13": engine13, "engine14": engine14, "engine15": engine15, "engine16": engine16, "engine17": engine17, "engine18": engine18, "engine19": engine19, "bugotcchecker": bugotc, "mtgshift": mtgshift, "trendfilter": trendfilter, "otctest": otctest, "realtest": otctest}
    keep = []
    for line in _head_cmds_all().split("\n"):
        m = re.match(r"/(engine\d+|otctest|realtest|bugotcchecker|mtgshift|trendfilter)\b", line)
        if m and mods.get(m.group(1)) is None:
            continue
        keep.append(line)
    return "\n".join(keep)


# ---------------------------------------------------------------- scan
async def do_scan(progress, min_wr=None, only=None):
    """Returns (run_id, summary_text, new_rules_text). Raises RuntimeError with a Bengali message on setup problems."""
    if not source.enabled():
        raise RuntimeError("DATABASE_URL_1/2/3 সেট করা নেই (লাইভ বটের ক্যান্ডেল ডেটাবেজ)।")
    if not rdb.enabled():
        raise RuntimeError("RESULTS_DATABASE_URL সেট করা নেই (ইঞ্জিনের নিজের আলাদা Neon ডেটাবেজ)।")
    async with SCAN_LOCK:
        p = dict(PARAMS)
        if min_wr:
            p["min_wr"] = min_wr
        t0 = time.time()
        prev = await asyncio.to_thread(rdb.latest_run)
        old_keys = await asyncio.to_thread(rdb.rule_keys, prev[0]) if prev else set()
        run_id = await asyncio.to_thread(rdb.new_run, json.dumps(dict(p, windows=WINDOWS)))
        plist = only or pairs.PAIRS
        rows_all, used, missing = [], [], []
        near_all = []
        p["near_out"] = near_all
        now = int(time.time())
        try:
            for i, pair in enumerate(plist):
                await progress("⏳ স্ক্যান চলছে: %d/%d • %s" % (i + 1, len(plist), pairs.pretty(pair)))
                ts, d = await asyncio.to_thread(source.load_dir, pair, now - SCAN_DAYS * 86400, now + 86400)
                if len(ts) < 5000:
                    missing.append(pairs.pretty(pair))
                    continue
                rows = await asyncio.to_thread(engine.scan_pair, pair, ts, d, WINDOWS, p)
                rows_all += rows
                used.append((pairs.pretty(pair), len(ts), int(ts[0]), int(ts[-1])))
            near_all.sort(key=lambda r: r["score"], reverse=True)
            rows_all.sort(key=lambda r: (r["robust"], r["score"]), reverse=True)
            rows_all = rows_all[:MAX_KEEP]
            await progress("💾 রেজাল্ট সেভ হচ্ছে…")
            for k in range(0, len(rows_all), 500):
                await asyncio.to_thread(rdb.add_rows, run_id, rows_all[k:k + 500])
            n_rob = sum(1 for r in rows_all if r["robust"])
            note = json.dumps(dict(pairs=len(used), missing=missing, rows=len(rows_all), robust=n_rob,
                                   took=int(time.time() - t0), min_wr=p["min_wr"]))
            p.pop("near_out", None)
            await asyncio.to_thread(rdb.finish_run, run_id, "done", note)
        except Exception as e:
            await asyncio.to_thread(rdb.finish_run, run_id, "failed", str(e)[:200])
            raise
        live.invalidate()
    days = ""
    if used:
        days = "%d দিনের মতো ডেটা" % ((max(u[3] for u in used) - min(u[2] for u in used)) // 86400)
    rob = engine.dedupe([r for r in rows_all if r["robust"]])
    txt = "🐞 স্ক্যান শেষ (%d সেকেন্ড)\n%d পেয়ার স্ক্যান হলো • %s\n" % (int(time.time() - t0), len(used), days)
    if missing:
        txt += "ডেটা নেই/কম: %s\n" % ", ".join(missing)
    txt += "টেস্ট-পাস বাগ: %d টা (একই বাগের ভ্যারিয়েন্ট এক ধরে) • মোট প্রার্থী (সব ভ্যারিয়েন্ট): %d টা\n" % (len(rob), len(rows_all))
    if rob:
        txt += "\nসেরা ৮টা:\n" + "\n".join(fmt_rule(i + 1, r) for i, r in enumerate(rob[:8])) + "\n\n" + LEGEND
    else:
        txt += "\nএই শর্তে কোনো বাগ টেস্টে টেকেনি।"
        if near_all:
            txt += (" সবচেয়ে কাছাকাছি ৬টা (পাস করেনি) দেখো:\n" +
                    "\n".join(fmt_rule(i + 1, dict(r, robust=False)) for i, r in enumerate(engine.dedupe(near_all)[:6])) +
                    "\n\n'কয়েন-ফ্লিপ' = শুধু ভাগ্যে যা আসত (MTG ছাড়া ৫০%%, MTG১ ৭৫%%, MTG২ ৮৭.৫%%)। কাছাকাছি তালিকার WR এর কাছাকাছি হলে ওটা বাগ না, শুধু ভাগ্য।")
    new_txt = ""
    if prev:
        fresh = [r for r in rob if "|".join(str(r[k]) for k in ("pair", "minute", "side", "mtg", "hs", "he", "nloss")) not in old_keys]
        if fresh:
            new_txt = "🆕 আগের স্ক্যানের পর নতুন বাগ (%d টা):\n" % len(fresh) + "\n".join(fmt_rule(i + 1, r) for i, r in enumerate(fresh[:5]))
    SCAN.update(text=txt.split("\n")[0], at=time.time())
    return run_id, txt, new_txt


def parse_scan_args(args):
    min_wr, only = None, []
    for a in args:
        for tok in a.replace(",", " ").split():
            try:
                v = float(tok)
                min_wr = v / 100.0 if v >= 1 else v
            except ValueError:
                p = pairs.norm(tok)
                if p:
                    only.append(p)
    return min_wr, only or None


async def cmd_scan(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return await deny(update)
    msg = update.effective_message
    if SCAN_LOCK.locked():
        return await msg.reply_text("স্ক্যান আগে থেকেই চলছে, শেষ হলে জানাবো।")
    min_wr, only = parse_scan_args(ctx.args or [])
    prog = await msg.reply_text("⏳ স্ক্যান শুরু…")

    async def progress(t):
        try:
            await prog.edit_text(t)
        except BadRequest:
            pass

    async def job():
        try:
            _, txt, new_txt = await do_scan(progress, min_wr, only)
        except Exception as e:  # noqa
            log.exception("scan failed")
            return await progress("❌ স্ক্যান হয়নি: %s" % e)
        try:
            await prog.delete()
        except Exception:  # noqa
            pass
        for part in chunks(txt):
            await send(msg.chat_id, part)
        if new_txt:
            await send(msg.chat_id, new_txt)

    ctx.application.bot_data["scan_job"] = asyncio.create_task(job())


# ---------------------------------------------------------------- /bugs, /csv
PAGE = 8


async def bugs_page(robust, page):
    run = await asyncio.to_thread(rdb.latest_run)
    if not run:
        return "এখনো কোনো স্ক্যান হয়নি। /scan চাপো।", None
    if robust:
        allr = engine.dedupe(await asyncio.to_thread(rdb.get_bugs, run[0], True, 600, 0))
        total = len(allr)
        rows = allr[page * PAGE:(page + 1) * PAGE]
    else:
        total = await asyncio.to_thread(rdb.count_bugs, run[0], False)
        rows = await asyncio.to_thread(rdb.get_bugs, run[0], False, PAGE, page * PAGE)
    when = dt.datetime.fromtimestamp(run[2], pairs.BDT).strftime("%d/%m %H:%M")
    if not rows:
        return "এই তালিকা ফাঁকা। (স্ক্যান: %s)" % when, None
    txt = "%s তালিকা • মোট %d • স্ক্যান %s\n\n" % ("টেস্ট-পাস (ভ্যারিয়েন্ট মেলানো)" if robust else "সব প্রার্থী (সব ভ্যারিয়েন্ট)", total, when)
    txt += "\n".join(fmt_rule(page * PAGE + i + 1, r) for i, r in enumerate(rows)) + "\n\n" + LEGEND
    nav = []
    if page > 0:
        nav.append(Btn("◀", callback_data="bg:%d:%d" % (robust, page - 1)))
    if (page + 1) * PAGE < total:
        nav.append(Btn("▶", callback_data="bg:%d:%d" % (robust, page + 1)))
    rows_kb = [nav] if nav else []
    rows_kb.append([Btn("সব প্রার্থী দেখো" if robust else "শুধু টেস্ট-পাস দেখো", callback_data="bg:%d:0" % (0 if robust else 1))])
    return txt, Markup(rows_kb)


async def cmd_bugs(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return await deny(update)
    try:
        txt, kb = await bugs_page(1, 0)
    except Exception as e:  # noqa
        return await update.effective_message.reply_text("ডেটাবেজ সমস্যা: %s" % e)
    await update.effective_message.reply_text(txt[:4000], reply_markup=kb)


async def on_bugs_cb(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    if not allowed(update):
        return await q.answer("অনুমতি নেই", show_alert=True)
    await q.answer()
    _, r, p = q.data.split(":")
    txt, kb = await bugs_page(int(r), int(p))
    try:
        await q.edit_message_text(txt[:4000], reply_markup=kb)
    except BadRequest:
        pass


async def cmd_csv(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return await deny(update)
    run = await asyncio.to_thread(rdb.latest_run)
    if not run:
        return await update.effective_message.reply_text("এখনো কোনো স্ক্যান হয়নি।")
    rows = await asyncio.to_thread(rdb.get_bugs, run[0], False, 5000, 0)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["pair", "minute", "side", "window_bdt", "mtg", "after_losses", "wins", "total", "winrate_%",
                "test_wins", "test_total", "test_winrate_%", "max_back2back_loss", "coin_flip_%", "robust"])
    for r in rows:
        w.writerow([pairs.pretty(r["pair"]), r["minute"], r["side"], "%02d-%02d" % (r["hs"], r["he"]), r["mtg"],
                    r["nloss"], r["w"], r["n"], round(100.0 * r["w"] / r["n"], 1), r["wte"], r["nte"],
                    round(100.0 * r["wte"] / r["nte"], 1) if r["nte"] else "", r["maxl"], round(100 * r["base"], 1),
                    "yes" if r["robust"] else "no"])
    data = io.BytesIO(buf.getvalue().encode("utf-8-sig"))
    data.name = "bug_signals_%s.csv" % dt.datetime.now(pairs.BDT).strftime("%Y%m%d_%H%M")
    await update.effective_message.reply_document(data, caption="%d টা প্রার্থী (টেস্ট-পাস আগে)" % len(rows))


# ---------------------------------------------------------------- /live
def live_text(cf, rules):
    st = "🟢 চালু" if cf["on"] else "🔴 বন্ধ"
    t = "লাইভ অ্যালার্ট: %s\nওয়াচলিস্ট: সেরা %d টা টেস্ট-পাস বাগ (প্রতি পেয়ার/মিনিট/দিক/উইন্ডোতে সেরা ভ্যারিয়েন্ট)\n" % (st, cf["top"])
    t += "অ্যালার্ট যায় স্লটের ~%d সেকেন্ড আগে। শুধু যে পেয়ারের স্লট আসছে, তার আজকের ক্যান্ডেল OANDA থেকে নেয় (Neon-এ হাত দেয় না)।\n" % live.LEAD
    if not oanda.enabled():
        t += "❌ OANDA_KEY সেট করা নেই, অ্যালার্ট কাজ করবে না।\n"
    if rules:
        t += "\nএখন যা দেখছে:\n" + "\n".join(
            "• %s :%02d %s %02d–%02d %s%s" % (pairs.pretty(r["pair"]), r["minute"], r["side"], r["hs"], r["he"],
                                              "No-MTG" if r["mtg"] == 0 else "MTG%d" % r["mtg"],
                                              "" if r["nloss"] == 0 else " (%d লসের পর)" % r["nloss"]) for r in rules[:20])
    else:
        t += "\nওয়াচলিস্ট ফাঁকা — অটো স্ক্যান শেষ হলে ভরবে।"
    return t


def live_kb(cf):
    return Markup([[Btn("🔴 বন্ধ করো" if cf["on"] else "🟢 চালু করো", callback_data="lv:" + ("off" if cf["on"] else "on"))],
                   [Btn(("✔ " if cf["top"] == n else "") + "Top %d" % n, callback_data="lv:top:%d" % n) for n in (5, 10, 20)]])


async def cmd_live(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return await deny(update)
    try:
        cf = await live.cfg(force=True)
        rules = await live.watchlist(force=True)
    except Exception as e:  # noqa
        return await update.effective_message.reply_text("ডেটাবেজ সমস্যা: %s" % e)
    await update.effective_message.reply_text(live_text(cf, rules)[:4000], reply_markup=live_kb(cf))


async def on_live_cb(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    if not allowed(update):
        return await q.answer("অনুমতি নেই", show_alert=True)
    await q.answer()
    parts = q.data.split(":")
    if parts[1] == "on":
        chat = int(LIVE_CHAT_ID) if LIVE_CHAT_ID.lstrip("-").isdigit() else q.message.chat_id
        await live.set_cfg(on=True, chat=chat)
    elif parts[1] == "off":
        await live.set_cfg(on=False)
    elif parts[1] == "top":
        await live.set_cfg(top=int(parts[2]))
        live.invalidate()
    cf = await live.cfg(force=True)
    rules = await live.watchlist(force=True)
    try:
        await q.edit_message_text(live_text(cf, rules)[:4000], reply_markup=live_kb(cf))
    except BadRequest:
        pass


# ---------------------------------------------------------------- /status /data /id
def ago(t):
    if not t:
        return "—"
    s = int(time.time() - t)
    return "%d সেকেন্ড আগে" % s if s < 120 else "%d মিনিট আগে" % (s // 60) if s < 7200 else "%d ঘণ্টা আগে" % (s // 3600)


async def cmd_status(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return await deny(update)
    L = []
    L.append("ক্যান্ডেল ডেটাবেজ (পড়ার জন্য): %s" % ("%d টা" % len(source.URLS) if source.enabled() else "❌ সেট করা নেই"))
    L.append("OTC ক্যান্ডেল ডেটাবেজ (পড়ার জন্য): %s" % ("%d টা" % len(source.OTC_URLS) if source.otc_enabled() else "❌ সেট করা নেই"))
    L.append("রেজাল্ট ডেটাবেজ: %s" % ("✅" if rdb.enabled() else "❌ সেট করা নেই"))
    L.append("OANDA (লাইভ অ্যালার্টের ক্যান্ডেল): %s • রিকোয়েস্ট এই সেশনে %d টা%s" % (
        "✅" if oanda.enabled() else "❌ OANDA_KEY নেই", live.DIAG["requests"],
        (" • সমস্যা: " + oanda.STATE["err"]) if oanda.STATE["err"] else ""))
    try:
        run = await asyncio.to_thread(rdb.latest_run)
        if run:
            note = json.loads(run[3] or "{}")
            L.append("শেষ স্ক্যান: %s • %d পেয়ার • টেস্ট-পাস %s টা" % (ago(run[2]), note.get("pairs", 0), note.get("robust", "?")))
        else:
            L.append("শেষ স্ক্যান: এখনো হয়নি")
        cf = await live.cfg(force=True)
        L.append("লাইভ অ্যালার্ট: %s (Top %d)" % ("🟢 চালু" if cf["on"] else "🔴 বন্ধ", cf["top"]))
        w, l, u, o = live.tally(live.day_start(int(time.time())))
        L.append("আজকের অ্যালার্ট: ✅ %d • ❌ %d • ❔ %d • চলমান %d" % (w, l, u, o))
    except Exception as e:  # noqa
        L.append("ডেটাবেজ সমস্যা: %s" % e)
    D = live.DIAG
    L.append("শেষ অ্যালার্ট-চেক: %s" % ago(D["tick_at"]))
    if D["last_alert"]:
        L.append("শেষ অ্যালার্ট: %s %s (%s)" % (D["last_alert"][1], D["last_alert"][2], ago(D["last_alert"][0])))
    if D["skipped"]:
        L.append("শেষ বাদ পড়া: " + D["skipped"])
    if SCAN_LOCK.locked():
        L.append("⏳ স্ক্যান এখন চলছে")
    L.append("শর্ত: WR ≥ %d%% • নমুনা ≥ %d (লসের পরে ≥ %d) • কয়েন-ফ্লিপের চেয়ে অন্তত +%d%% বেশি" % (
        PARAMS["min_wr"] * 100, PARAMS["min_n"], PARAMS["min_n_cond"], PARAMS["min_edge"] * 100))
    await update.effective_message.reply_text("\n".join(L))


async def cmd_data(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return await deny(update)
    otc = bool(ctx.args) and ctx.args[0].lower() == "otc"
    if otc and not source.otc_enabled():
        return await update.effective_message.reply_text("OTC_DATABASE_URL_* সেট করা নেই।")
    if not otc and not source.enabled():
        return await update.effective_message.reply_text("DATABASE_URL_* সেট করা নেই।")
    msg = await update.effective_message.reply_text("ডেটা দেখছি…")
    L = ["🧪 OTC মার্কেট ডেটা:"] if otc else []
    for p in (pairs.OTC_PAIRS if otc else pairs.PAIRS):
        try:
            lo, hi = await asyncio.to_thread(source.bounds, p)
        except Exception as e:  # noqa
            L.append("%s: ❌ %s" % (pairs.pretty(p), e))
            continue
        if lo is None:
            L.append("%s: ডেটা নেই" % pairs.pretty(p))
        else:
            L.append("%s: %d দিন • শেষ ক্যান্ডেল %s" % (pairs.pretty(p), (hi - lo) // 86400,
                                                      dt.datetime.fromtimestamp(hi, pairs.BDT).strftime("%d/%m %H:%M")))
    await msg.edit_text("\n".join(L)[:4000])


async def cmd_db(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    """/db = real + OTC, /db real, /db otc : every Neon candle database (size, pairs, rows, days stored) + how long a back-test can be."""
    if not allowed(update):
        return await deny(update)
    arg = (ctx.args[0].lower() if ctx.args else "")
    mk = ["otc"] if arg == "otc" else ["real"] if arg in ("real", "r") else ["real", "otc"]
    limit = _f("DB_LIMIT_MB", "1024")
    for m in mk:
        title = "🧪 OTC মার্কেট" if m == "otc" else "📈 রিয়েল মার্কেট"
        if (m == "otc" and not source.otc_enabled()) or (m == "real" and not source.enabled()):
            await update.effective_message.reply_text("%s: %s সেট করা নেই।" % (title, "OTC_DATABASE_URL_*" if m == "otc" else "DATABASE_URL_*"))
            continue
        msg = await update.effective_message.reply_text("%s: ডাটাবেজ দেখছি…" % title)
        try:
            dbs = await asyncio.to_thread(source.db_overview, m)
        except Exception as e:  # noqa
            await msg.edit_text("❌ %s: %s" % (title, e))
            continue
        L = ["%s — ডাটাবেজ ও জমা ডেটা" % title, ""]
        tot_mb, tot_rows, spans = 0.0, 0, []
        for d in dbs:
            if d["err"]:
                L += ["DB%d: ❌ %s" % (d["i"], d["err"]), ""]
                continue
            tot_mb += d["mb"]
            tot_rows += d["rows"]
            L.append("DB%d: %.0f MB / %d MB (%d%%) • %d পেয়ার • %d সারি" % (d["i"], d["mb"], limit, round(d["mb"] * 100 / limit), len(d["pairs"]), d["rows"]))
            for p in d["pairs"]:
                days = (p["hi"] - p["lo"]) // 86400 + 1
                spans.append((days, p["pair"], p["lo"], p["hi"]))
                f = lambda t: dt.datetime.fromtimestamp(t, pairs.BDT).strftime("%d/%m/%y")  # noqa: E731
                L.append("  %s: %d দিন • %s → %s • %d ক্যান্ডেল" % (pairs.pretty(p["pair"]) if not p["pair"].startswith("_") else p["pair"], days, f(p["lo"]), f(p["hi"]),
                                                                     p["n"]))
            L.append("")
        L.append("মোট: %.0f MB • %d সারি" % (tot_mb, tot_rows))
        if spans:
            lo_d = min(spans)
            hi_d = max(spans)
            L.append("")
            L.append("🔎 ব্যাক-টেস্ট: সবচেয়ে কম ডেটা %s = %d দিন, সবচেয়ে বেশি %s = %d দিন।" % (pairs.pretty(lo_d[1]), lo_d[0], pairs.pretty(hi_d[1]), hi_d[0]))
            L.append("সব পেয়ারে একসাথে সর্বোচ্চ ≈ %d দিন (যেটার ডেটা কম, ওটার দিনেই থামে)। ইঞ্জিনে সীমা %d দিন।" % (lo_d[0], E3_MAX_DAYS))
        txt = "\n".join(L)
        chunks, cur = [], ""
        for line in txt.split("\n"):
            if len(cur) + len(line) + 1 > 3900:
                chunks.append(cur)
                cur = line
            else:
                cur = cur + "\n" + line if cur else line
        chunks.append(cur)
        await msg.edit_text(chunks[0])
        for ch in chunks[1:]:
            await update.effective_message.reply_text(ch)


async def cmd_check(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    """/check USDJPY 30 UP 12-24 : numbers of ONE slot (your known bug) over all stored days."""
    if not allowed(update):
        return await deny(update)
    msg = update.effective_message
    a = ctx.args or []
    usage = "ব্যবহার: /check USDJPY 30 UP 12-24\n(পেয়ার, ঘণ্টার কত মিনিট, UP বা DOWN, সময়-উইন্ডো UTC+6; উইন্ডো না দিলে 0-24)"
    try:
        pair = pairs.norm(a[0])
        minute = int(a[1])
        side = {"UP": 1, "DOWN": -1}[a[2].upper()]
        hs, he = (int(x) for x in (a[3] if len(a) > 3 else "0-24").split("-"))
        assert pair and 0 <= minute < 60 and 0 <= hs < he <= 24
    except Exception:  # noqa
        return await msg.reply_text(usage)
    if not source.enabled():
        return await msg.reply_text("DATABASE_URL_* সেট করা নেই।")
    wait = await msg.reply_text("⏳ ডেটা পড়ছি…")
    try:
        now = int(time.time())
        ts, d = await asyncio.to_thread(source.load_dir, pair, now - SCAN_DAYS * 86400, now + 86400)
        if len(ts) < 5000:
            return await wait.edit_text("এই পেয়ারের ডেটা কম/নেই।")
        res = await asyncio.to_thread(engine.check_slot, ts, d, side, minute, hs, he)
    except Exception as e:  # noqa
        return await wait.edit_text("❌ %s" % e)
    L = ["%s | :%02d %s | %02d–%02d | %d দিনের মতো ডেটা" % (pairs.pretty(pair), minute, "UP" if side == 1 else "DOWN", hs, he,
                                                      (ts[-1] - ts[0]) // 86400)]
    for r in res:
        L.append("")
        L.append("%s: উইন রেট %s (%d/%d) • কয়েন-ফ্লিপ হতো %d%% • টেস্ট অংশে %s (%d)" % (
            "No-MTG" if r["mtg"] == 0 else "MTG%d" % r["mtg"], pct(r["w"][0], r["n"][0]), r["w"][0], r["n"][0],
            round(100 * r["base"]), pct(r["wte"], r["nte"]), r["nte"]))
        L.append("   সর্বোচ্চ ব্যাক-টু-ব্যাক লস (একদিনে): %d" % r["maxl"])
        L.append("   লসের পর ট্রেড: " + " • ".join("%d লস → %s (%d)" % (N, pct(r["w"][N], r["n"][N]), r["n"][N]) for N in (1, 2, 3)))
    await wait.edit_text("\n".join(L)[:4000])


async def cmd_id(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.effective_message.reply_text("তোমার Telegram ID: %d" % update.effective_user.id)


async def cmd_start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return await deny(update)
    await update.effective_message.reply_text(
        "🐞 বাগ সিগন্যাল ইঞ্জিন\n\n"
        "এক বছরের মতো M1 ক্যান্ডেল স্ক্যান করে এমন সময়ভিত্তিক প্যাটার্ন খোঁজে, যেখানে উইন রেট বেশি আর ব্যাক-টু-ব্যাক লস কম, "
        "আর আলাদা টেস্ট পিরিয়ডে যাচাই করে।\n\n" + head_cmds())


# ---------------------------------------------------------------- /engine2  (Back Signal Discovery)

# ---------------------------------------------------------------- market switch (Real / OTC) shared by /engine3 4 6 8 9 10
def mkt_row(tag, st):
    return [Btn(("✅ " if st.get("mkt", "real") == v else "") + lb, callback_data="%s:mk:%s" % (tag, v))
            for v, lb in (("real", "🌍 রিয়েল মার্কেট"), ("otc", "🧪 OTC মার্কেট"))]


def with_market(tag, st):
    """Decorator for eN_kb(): puts the Real / OTC buttons on top of the main page."""
    def deco(fn):
        def inner():
            kb = fn()
            if st.get("page", "main") != "main":
                return kb
            return Markup([mkt_row(tag, st)] + [list(r) for r in kb.inline_keyboard])
        inner.__name__ = fn.__name__
        return inner
    return deco


def with_market_text(st, tag=None):
    """Decorator for eN_text(): adds the market line at the end."""
    def deco(fn):
        def inner():
            t = fn().replace("@@HRS@@", "পুরো ২৪ ঘণ্টা, ০০টা–২৩টা" if st.get("mkt", "real") == "otc" else "১২টা–২৩টা")
            if st.get("mkt", "real") == "otc":
                t += ("\n\n🧪 মার্কেট: OTC — পুরো ২৪ ঘণ্টা (০০:০০–২৩:৫৯) স্ক্যান; ডেটা OTC Neon ডাটাবেজ থেকে (একদিন আগের পর্যন্ত, লাইভ ডেটা নেই)।"
                      "\nপেয়ার বাছাই করার আগে মার্কেট ঠিক আছে কি না দেখে নাও।")
                if tag == "e10":
                    t += "\nOTC-তে শুধু মিনিটের তালিকা/PDF/CSV হয় — লাইভ অ্যালার্ট শুধু রিয়েল মার্কেটে।"
            else:
                t += "\n\n🌍 মার্কেট: রিয়েল — দুপুর ১২:০০ থেকে ২৩:৫৯ (BDT)"
            return t
        inner.__name__ = fn.__name__
        return inner
    return deco


def data_missing(plist):
    """None when every database the pairs need is configured, else a Bengali message."""
    if any(not pairs.is_otc(p) for p in plist) and not source.enabled():
        return "DATABASE_URL_1/2/3 সেট করা নেই (রিয়েল মার্কেটের ক্যান্ডেল ডেটাবেজ)।"
    if any(pairs.is_otc(p) for p in plist) and not source.otc_enabled():
        return "OTC_DATABASE_URL_1/2/3 সেট করা নেই (OTC মার্কেটের ক্যান্ডেল ডেটাবেজ)।"
    return None


E2 = dict(months=12, side="BOTH", mtg="BOTH", acc=0.80, nmin=300)
E2_PAYOUT = _f("E2_PAYOUT", "0.85")      # broker payout, 0.85 = 85%
E2_MULT = _f("E2_MTG_MULT", "2.2")        # stake multiplier of the MTG step (for the EV number)
E2_Z = _f("E2_Z", "0")                    # 0 = automatic (Bonferroni, depends on how many slots are tested)
E2_ICON = {"valid": "✅", "low": "🟡", "overfit": "❌", "no": "▫️"}
E2_LEGEND = ("✅ = প্রথম অংশে খুঁজে পাওয়া, শেষ অংশে (OOS) আর প্রতি মাসে/তিন ভাগে টিকেছে • 🟡 = নমুনা কম, কম ভরসা • "
             "❌ = ওভারফিট (শুধু আগের ডেটায় ভালো)\n"
             "OOS = শেষ ১/৩ অংশ, যেটা বাগ খোঁজার সময় দেখা হয়নি। 'রিকভারি 2L' = ঠিক ২টা সিগন্যাল পরপর লসের পরের সিগন্যালের উইন রেট (সংখ্যা = কতবার ঘটেছে)। "
             "EV = প্রথম স্টেকের ইউনিটে প্রতি সিগন্যালে গড় লাভ/লস (পেআউট %d%%, MTG গুণ %.1f ধরে)। সময় UTC+6 ফিক্সড।" % (round(E2_PAYOUT * 100), E2_MULT))


def e2_text():
    side = E2["side"]
    mtg = {"NON": "No-MTG", "MTG1": "MTG1", "BOTH": "No-MTG + MTG1"}[E2["mtg"]]
    return ("🔬 ইঞ্জিন ২ — Back Signal Discovery\n\n"
            "সব ২০ পেয়ার × প্রতি ঘণ্টার ০–৫৯ মিনিট × UP/DOWN × MTG। প্রথম ২/৩ অংশে প্যাটার্ন খোঁজে, শেষ ১/৩ অংশে (OOS) যাচাই করে, "
            "প্রতি মাসের স্থিতিশীলতা দেখে, ধারাবাহিক সিগন্যাল-লস (দিন ভাঙে না) গোনে।\n\n"
            "⚙️ এখনকার সেটিং:\n• সময়কাল: %d মাস\n• দিক: %s\n• MTG: %s\n• ন্যূনতম অ্যাকুরেসি: %d%%\n• ন্যূনতম নমুনা (ট্রেইন অংশে): %d\n\n"
            "নির্দিষ্ট পেয়ার চাইলে: /engine2 USDJPY EURJPY\nসেটিং বদলে ▶️ চালাও চাপো।" % (
                E2["months"], side, mtg, round(E2["acc"] * 100), E2["nmin"]))


def e2_kb():
    def row(label, key, vals, fmt):
        return [Btn(("✔ " if E2[key] == v else "") + fmt(v), callback_data="e2:%s:%s" % (key, v)) for v in vals]
    rows = [row("m", "months", (3, 4, 6, 9, 12), lambda v: "%dM" % v),
            row("s", "side", ("UP", "DOWN", "BOTH"), str),
            row("g", "mtg", ("NON", "MTG1", "BOTH"), lambda v: {"NON": "No-MTG", "MTG1": "MTG1", "BOTH": "দুটোই"}[v]),
            row("a", "acc", (0.6, 0.7, 0.8), lambda v: "%d%%" % round(v * 100)),
            row("a", "acc", (0.85, 0.9, 0.95), lambda v: "%d%%" % round(v * 100)),
            row("n", "nmin", (100, 300, 1000), lambda v: "নমুনা≥%d" % v),
            [Btn("▶️ চালাও (সব পেয়ার)", callback_data="e2:run:0")]]
    return Markup(rows)


def fmt2(i, r):
    mtg = "No-MTG" if r["mtg"] == 0 else "MTG%d" % r["mtg"]
    rec = " ".join("%dL→%s(%d)" % (N + 1, pct(r["rec_w"][N], r["rec_n"][N]), r["rec_n"][N]) for N in range(4))
    return ("%s%d. %s | :%02d %s | %s\n"
            "    ট্রেইন %s (%d) • OOS %s (%d) • মোট %s (%d/%d)\n"
            "    Normal %s • MTG-জয় %d • লস %d • ডোজি %d • সর্বোচ্চ লস %d\n"
            "    রিকভারি: %s\n"
            "    মাস %d/%d ভালো • EV %+.2f" % (
                E2_ICON[r["status"]], i, pairs.pretty(r["pair"]), r["minute"], r["side"], mtg,
                pct(r["wtr"], r["ntr"]), r["ntr"], pct(r["wte"], r["nte"]), r["nte"], pct(r["w"], r["n"]), r["w"], r["n"],
                pct(r["nw"], r["n"]), r["mw"], r["loss"], r["doji"], r["maxl"], rec, r["months_ok"], r["months_tot"], r["ev"]))


def e2_csv(rows, months):
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["status", "pair", "minute", "side", "mtg", "period_months", "total_signals", "normal_win", "mtg_win", "final_win",
                "final_loss", "doji", "normal_acc_%", "final_acc_%", "coin_flip_%", "train_acc_%", "train_n", "oos_acc_%", "oos_n",
                "max_consec_loss", "rec1_acc_%", "rec1_n", "rec2_acc_%", "rec2_n", "rec3_acc_%", "rec3_n", "rec4_acc_%", "rec4_n",
                "rec5_acc_%", "rec5_n", "months_good", "months_total", "folds_ok", "EV_per_signal"])
    P = lambda a, b: round(100.0 * a / b, 1) if b else ""   # noqa
    for r in rows:
        line = [r["status"], pairs.pretty(r["pair"]), r["minute"], r["side"], r["mtg"], months, r["n"], r["nw"], r["mw"], r["w"], r["loss"],
                r["doji"], P(r["nw"], r["n"]), P(r["w"], r["n"]), round(100 * r["base"], 1), P(r["wtr"], r["ntr"]), r["ntr"],
                P(r["wte"], r["nte"]), r["nte"], r["maxl"]]
        for N in range(engine2.NREC):
            line += [P(r["rec_w"][N], r["rec_n"][N]), r["rec_n"][N]]
        line += [r["months_ok"], r["months_tot"], "yes" if r["fold_ok"] else "no", round(r["ev"], 3)]
        w.writerow(line)
    return io.BytesIO(buf.getvalue().encode("utf-8-sig"))


async def do_engine2(progress, only=None):
    """-> (text, csv BytesIO). Reads candles read-only, nothing is written to any database."""
    if not source.enabled():
        raise RuntimeError("DATABASE_URL_1/2/3 সেট করা নেই (লাইভ বটের ক্যান্ডেল ডেটাবেজ)।")
    async with SCAN_LOCK:       # same lock as /scan: two heavy jobs at once would eat Render's small RAM
        t0 = time.time()
        plist = only or pairs.PAIRS
        sides = ["UP", "DOWN"] if E2["side"] == "BOTH" else [E2["side"]]
        mtgs = {"NON": [0], "MTG1": [1], "BOTH": [0, 1]}[E2["mtg"]]
        n_tests = len(plist) * 60 * len(sides) * len(mtgs)
        z = E2_Z or engine2.bonferroni_z(n_tests)
        p = dict(min_acc=E2["acc"], min_n=E2["nmin"], min_test_n=max(30, E2["nmin"] // 3), z=z, split=PARAMS["split"],
                 sides=sides, mtgs=mtgs, minutes=range(60), payout=E2_PAYOUT, mult=E2_MULT)
        now = int(time.time())
        allrows, quals, missing = [], [], []
        for i, pair in enumerate(plist):
            await progress("⏳ ইঞ্জিন ২: %d/%d • %s" % (i + 1, len(plist), pairs.pretty(pair)))
            ts, d = await asyncio.to_thread(source.load_dir, pair, now - E2["months"] * 30 * 86400, now + 86400)
            if len(ts) < 5000:
                missing.append(pairs.pretty(pair))
                continue
            rows, q = await asyncio.to_thread(engine2.scan_pair, pair, ts, d, p)
            allrows += rows
            quals.append(q)
    engine2.sort_rows(allrows)
    cnt = {k: sum(1 for r in allrows if r["status"] == k) for k in ("valid", "low", "overfit", "no")}
    valid = engine.dedupe([r for r in allrows if r["status"] == "valid"])
    txt = "🔬 ইঞ্জিন ২ শেষ (%d সেকেন্ড)\n%d পেয়ার • %d মাসের ডেটা চাওয়া হয়েছে • %d টা স্লট পরীক্ষা (সব ৬০ মিনিট)\n" % (
        int(time.time() - t0), len(quals), E2["months"], len(allrows))
    if quals:
        txt += "ডেটার মান: গড় কভারেজ %d%% (বাজার-খোলা দিনে) • ডোজি %.2f%% • গড় %d ট্রেডিং-দিন\n" % (
            round(100 * sum(q["coverage"] for q in quals) / len(quals)), 100 * sum(q["doji"] for q in quals) / len(quals),
            sum(q["days"] for q in quals) // len(quals))
    if missing:
        txt += "ডেটা নেই/কম: %s\n" % ", ".join(missing)
    txt += ("কড়াকড়ি: z = %.2f (%d টা টেস্ট ধরে ভুয়া বাগ আটকাতে) • ন্যূনতম WR %d%% • নমুনা ≥ %d\n"
            "✅ %d • 🟡 %d • ❌ ওভারফিট %d • বাকি (প্রার্থী না) %d\n" % (
                z, n_tests, round(E2["acc"] * 100), E2["nmin"], cnt["valid"], cnt["low"], cnt["overfit"], cnt["no"]))
    if valid:
        txt += "\nসেরা ✅ বাগ (একই বাগের ভ্যারিয়েন্ট এক ধরে):\n" + "\n".join(fmt2(i + 1, r) for i, r in enumerate(valid[:8]))
    else:
        txt += "\nএই শর্তে কোনো ✅ বাগ নেই — এটা অস্বাভাবিক কিছু না, সত্যিকারের বাগ খুব বিরল।"
        near = [r for r in allrows if r["status"] != "no"][:5] or allrows[:5]
        if near:
            txt += "\nসবচেয়ে কাছাকাছি ৫টা (বাগ না, শুধু কাছাকাছি):\n" + "\n".join(fmt2(i + 1, r) for i, r in enumerate(near))
    txt += "\n\n" + E2_LEGEND
    return txt, e2_csv(allrows, E2["months"])


async def e2_job(chat_id, prog, only=None):
    async def progress(t):
        try:
            await prog.edit_text(t)
        except BadRequest:
            pass
    try:
        txt, data = await do_engine2(progress, only)
    except Exception as e:  # noqa
        log.exception("engine2 failed")
        return await progress("❌ ইঞ্জিন ২ হয়নি: %s" % e)
    try:
        await prog.delete()
    except Exception:  # noqa
        pass
    for part in chunks(txt):
        await send(chat_id, part)
    data.name = "engine2_%s.csv" % dt.datetime.now(pairs.BDT).strftime("%Y%m%d_%H%M")
    try:
        await APP.bot.send_document(chat_id, data, caption="ইঞ্জিন ২: সব স্লটের পূর্ণ তালিকা (✅ আগে)")
    except Exception:  # noqa
        log.exception("engine2 csv send")


async def cmd_engine2(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return await deny(update)
    msg = update.effective_message
    only = [p for p in (pairs.norm(t) for a in (ctx.args or []) for t in a.replace(",", " ").split()) if p]
    if only:
        if SCAN_LOCK.locked():
            return await msg.reply_text("একটা স্ক্যান আগে থেকেই চলছে, শেষ হলে আবার চেষ্টা করো।")
        prog = await msg.reply_text("⏳ ইঞ্জিন ২ শুরু…")
        ctx.application.bot_data["e2_job"] = asyncio.create_task(e2_job(msg.chat_id, prog, only))
        return
    await msg.reply_text(style.fancy(e2_text()), reply_markup=e2_kb(), parse_mode="HTML")


async def on_e2_cb(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    if not allowed(update):
        return await q.answer("অনুমতি নেই", show_alert=True)
    _, key, val = q.data.split(":")
    if key == "run":
        if SCAN_LOCK.locked():
            return await q.answer("একটা স্ক্যান চলছে, শেষ হলে চাপো।", show_alert=True)
        await q.answer("শুরু হচ্ছে…")
        prog = await q.message.reply_text("⏳ ইঞ্জিন ২ শুরু…")
        ctx.application.bot_data["e2_job"] = asyncio.create_task(e2_job(q.message.chat_id, prog))
        return
    await q.answer()
    E2[key] = {"months": int, "nmin": int, "acc": float}.get(key, str)(val)
    try:
        await q.edit_message_text(style.fancy(e2_text()), reply_markup=e2_kb(), parse_mode="HTML")
    except BadRequest:
        pass


# ---------------------------------------------------------------- /engine3  (Minute Grid: G/R table + win ratio, PDF / CSV)
E3 = dict(mkt="real", tf=1, months=3, out="PDF", mtg=3, pairs=[], minutes=[], page="main", wait=False)
E3_MTG = {0: "নন-MTG", 1: "MTG1", 2: "MTG2", 3: "MTG3"}
E3_MONTHS = {1: "1M", 2: "2M", 3: "3M", 6: "6M", 12: "1Y"}
E3_OUT = {"PDF": "PDF", "CSV": "CSV", "BOTH": "দুটোই"}
E3_PRESETS = (3, 4, 5, 6)          # /engine3 period buttons (+ ✏️ custom); /engine4 still uses E3_MONTHS
E3_MAX_DAYS = 365


E3_PERIOD_DAYS = {1: 30, 2: 60, 3: 90, 6: 180, 12: 365}


def e3_label(months):
    d = E3_PERIOD_DAYS.get(months) or max(1, int(round(months * 30)))      # same rule as engine3.period_days (no engine3.py needed)
    if d == 365:
        return "1Y"
    if d % 30 == 0 and d != 360:
        return "%dM" % (d // 30)
    return "%d দিন" % d


def e3_parse_period(txt):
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


@with_market_text(E3, "e3")
def e3_text():
    ps = ", ".join(pairs.pretty(p) for p in E3["pairs"]) or "— (বাছাই করোনি)"
    ms = " ".join(":%02d" % m for m in sorted(E3["minutes"])) or "— (বাছাই করোনি)"
    return ("🧮 ইঞ্জিন ৩ — মিনিট গ্রিড\n\n"
            "প্রতি ঘণ্টার (@@HRS@@, UTC+6) বাছাই করা মিনিটের ক্যান্ডেল G/R টেবিলে সাজায়, নন-MTG ও MTG1 উইনিং রেশিও এবং ব্যাক-টু-ব্যাক লস বের করে।\n\n"
            "⚙️ এখনকার সেটিং:\n• টাইম ফ্রেম: %d মিনিট\n• সময়কাল: %s\n• আউটপুট: %s\n• MTG: %s পর্যন্ত\n• পেয়ার: %s\n• মিনিট: %s\n\n"
            "পেয়ার ও মিনিট বাছাই করে ▶️ চালাও চাপো। (/engine3 USDJPY EURJPY লিখলে পেয়ার আগে থেকেই বাছা হবে)" % (
                E3["tf"], e3_label(E3["months"]), E3_OUT[E3["out"]], E3_MTG[E3["mtg"]], ps, ms))


@with_market("e3", E3)
def e3_kb():
    def tick(on, label):
        return ("✅ " if on else "") + label
    if E3["page"] == "pairs":
        rows, cur = [], []
        for p in pairs.plist(E3.get("mkt")):
            cur.append(Btn(tick(p in E3["pairs"], pairs.pretty(p)), callback_data="e3:tp:%s" % p))
            if len(cur) == 3:
                rows.append(cur)
                cur = []
        if cur:
            rows.append(cur)
        rows.append([Btn("সব পেয়ার", callback_data="e3:pall:0"), Btn("পরিষ্কার", callback_data="e3:pclr:0"), Btn("⬅️ ফিরে", callback_data="e3:pg:main")])
        return Markup(rows)
    if E3["page"] == "minutes":
        rows, cur = [], []
        for m in range(0, 60, E3["tf"]):
            cur.append(Btn(tick(m in E3["minutes"], "%02d" % m), callback_data="e3:tm:%d" % m))
            if len(cur) == 6:
                rows.append(cur)
                cur = []
        if cur:
            rows.append(cur)
        rows.append([Btn("সব মিনিট", callback_data="e3:mall:0"), Btn("পরিষ্কার", callback_data="e3:mclr:0"), Btn("⬅️ ফিরে", callback_data="e3:pg:main")])
        return Markup(rows)
    return Markup([
        [Btn(tick(E3["tf"] == v, "%d মিনিট" % v), callback_data="e3:tf:%d" % v) for v in (1, 3, 5)],
        [Btn(tick(E3["months"] == v, "%dM" % v), callback_data="e3:mo:%d" % v) for v in E3_PRESETS]
        + [Btn(tick(E3["months"] not in E3_PRESETS, "✏️ " + e3_label(E3["months"]) if E3["months"] not in E3_PRESETS else "✏️"), callback_data="e3:mo:custom")],
        [Btn(tick(E3["mtg"] == v, lb), callback_data="e3:mtg:%d" % v) for v, lb in E3_MTG.items()],
        [Btn(tick(E3["out"] == v, lb), callback_data="e3:out:%s" % v) for v, lb in E3_OUT.items()],
        [Btn("💱 পেয়ার (%d)" % len(E3["pairs"]), callback_data="e3:pg:pairs"), Btn("⏱ মিনিট (%d)" % len(E3["minutes"]), callback_data="e3:pg:minutes")],
        [Btn("▶️ চালাও", callback_data="e3:run:0")]])


async def e3_job(chat_id, prog, st):
    async def progress(t):
        try:
            await prog.edit_text(t)
        except BadRequest:
            pass
    _miss = data_missing(st["pairs"])
    if _miss:
        return await progress("❌ " + _miss)
    days = engine3.period_days(st["months"])
    stamp = dt.datetime.now(pairs.BDT).strftime("%Y%m%d_%H%M")
    missing = []
    try:
        async with SCAN_LOCK:       # same lock as /scan and /engine2 (Render's small RAM)
            for i, pair in enumerate(st["pairs"]):
                await progress("⏳ ইঞ্জিন ৩: %d/%d • %s" % (i + 1, len(st["pairs"]), pairs.pretty(pair)))
                now = int(time.time())
                ts, o, c = await asyncio.to_thread(source.load_oc, pair, now - (days + 10) * 86400, now + 86400)
                res = await asyncio.to_thread(engine3.analyze, pair, ts, o, c, st["tf"], st["months"], st["minutes"])
                if res is None:
                    missing.append(pairs.pretty(pair))
                    continue
                tag = "%s_M%d_%s" % (pair, st["tf"], stamp)
                head = "📊 %s • %d মিনিট • %s • %d ট্রেডিং-দিন (%s → %s)" % (
                    pairs.pretty(pair), st["tf"], e3_label(st["months"]), len(res["days"]),
                    engine3.day_date(res["d0"], res["days"][0]), engine3.day_date(res["d0"], res["days"][-1]))
                if st["out"] in ("PDF", "BOTH"):
                    await progress("⏳ PDF বানাচ্ছি: %s" % pairs.pretty(pair))
                    bio = await asyncio.to_thread(engine3.make_pdf, res, st["mtg"])
                    bio.name = "engine3_%s.pdf" % tag
                    await APP.bot.send_document(chat_id, bio, caption=head[:1000])
                if st["out"] in ("CSV", "BOTH"):
                    g, s = await asyncio.to_thread(engine3.make_csv, res, st["mtg"])
                    await APP.bot.send_document(chat_id, io.BytesIO(g), filename="engine3_grid_%s.csv" % tag, caption="G/R গ্রিড (প্রতি দিন × ঘণ্টা × মিনিট)")
                    await APP.bot.send_document(chat_id, io.BytesIO(s), filename="engine3_summary_%s.csv" % tag, caption="উইন রেশিও ও ব্যাক-টু-ব্যাক লস")
    except Exception as e:  # noqa
        log.exception("engine3 failed")
        return await progress("❌ ইঞ্জিন ৩ হয়নি: %s" % e)
    try:
        await prog.delete()
    except Exception:  # noqa
        pass
    if missing:
        await send(chat_id, "ডেটা নেই/কম: %s" % ", ".join(missing))
    await send(chat_id, "✅ ইঞ্জিন ৩ শেষ।")


async def cmd_engine3(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return await deny(update)
    only = [p for p in (pairs.norm(t) for a in (ctx.args or []) for t in a.replace(",", " ").split()) if p]
    if only:
        E3["pairs"] = list(dict.fromkeys(only))
        E3["mkt"] = "otc" if pairs.is_otc(only[0]) else "real"
    E3["page"] = "main"
    E3["wait"] = False
    E6["wait"] = False
    E8["wait"] = False
    E10["wait"] = False
    E11["wait"] = False
    E9["wait"] = False
    await update.effective_message.reply_text(style.fancy(e3_text()), reply_markup=e3_kb(), parse_mode="HTML")


async def on_e3_text(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    """Reply to the ✏️ custom-period prompt of /engine3 (ignored when nothing is awaited)."""
    if not allowed(update):
        return
    if E6["wait"]:
        return await on_e6_text(update, ctx)
    if E8["wait"]:
        return await on_e8_text(update, ctx)
    if E9["wait"]:
        return await on_e9_text(update, ctx)
    if E10["wait"]:
        return await on_e10_text(update, ctx)
    if E11["wait"]:
        return await on_e11_text(update, ctx)
    if not E3["wait"]:
        return
    months = e3_parse_period(update.effective_message.text or "")
    if months is None:
        return await tidy.err(update.effective_message, E3, "বুঝিনি। এভাবে লেখো: 7 / 7M / 45D / 1Y (১–%d দিনের মধ্যে)" % E3_MAX_DAYS)
    E3["months"] = months
    E3["wait"] = False
    E3["page"] = "main"
    await tidy.finish(update.effective_message, E3, style.fancy(e3_text()), e3_kb(), "HTML")


async def on_e3_cb(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    if not allowed(update):
        return await q.answer("অনুমতি নেই", show_alert=True)
    _, key, val = q.data.split(":", 2)
    if key == "run":
        if not E3["pairs"] or not E3["minutes"]:
            return await q.answer("আগে অন্তত একটা পেয়ার আর একটা মিনিট বাছো", show_alert=True)
        if SCAN_LOCK.locked():
            return await q.answer("একটা স্ক্যান চলছে, শেষ হলে চাপো।", show_alert=True)
        await q.answer("শুরু হচ্ছে…")
        prog = await q.message.reply_text("⏳ ইঞ্জিন ৩ শুরু…")
        st = dict(E3, pairs=list(E3["pairs"]), minutes=sorted(E3["minutes"]))
        ctx.application.bot_data["e3_job"] = asyncio.create_task(e3_job(q.message.chat_id, prog, st))
        return
    await q.answer()
    if key == "mk":
        E3["mkt"] = "otc" if val == "otc" else "real"
        E3["pairs"] = []
        E3["page"] = "main"
    elif key == "pg":
        E3["page"] = val
    elif key == "tf":
        E3["tf"] = int(val)
        E3["minutes"] = [m for m in E3["minutes"] if m % E3["tf"] == 0]
    elif key == "mo":
        if val == "custom":
            E3["wait"] = True
            E6["wait"] = False
            E8["wait"] = False
            E10["wait"] = False
            E11["wait"] = False
            E9["wait"] = False
            await tidy.ask(q, E3, 
                "✏️ কত দিনের ব্যাক-টেস্ট চাও লেখো:\n• মাস: 7 অথবা 7M\n• দিন: 45D\n• বছর: 1Y\n(সর্বোচ্চ %d দিন)" % E3_MAX_DAYS)
            return
        E3["wait"] = False
        E3["months"] = int(val)
    elif key == "out":
        E3["out"] = val
    elif key == "mtg":
        E3["mtg"] = int(val)
    elif key == "tp":
        E3["pairs"] = [p for p in E3["pairs"] if p != val] if val in E3["pairs"] else E3["pairs"] + [val]
    elif key == "pall":
        E3["pairs"] = list(pairs.plist(E3.get("mkt")))
    elif key == "pclr":
        E3["pairs"] = []
    elif key == "tm":
        m = int(val)
        E3["minutes"] = [x for x in E3["minutes"] if x != m] if m in E3["minutes"] else E3["minutes"] + [m]
    elif key == "mall":
        E3["minutes"] = list(range(0, 60, E3["tf"]))
    elif key == "mclr":
        E3["minutes"] = []
    try:
        await q.edit_message_text(style.fancy(e3_text()), reply_markup=e3_kb(), parse_mode="HTML")
    except BadRequest:
        pass


# ---------------------------------------------------------------- /engine6  (Ranked Minute Charts: like engine3, but GREEN / RED charts per mode ranked by lowest one-day B2B loss)
E6 = dict(mkt="real", tf=1, months=3, out="PDF", mtg=[0], pairs=[], minutes=[], page="main", wait=False)


@with_market_text(E6, "e6")
def e6_text():
    ps = ", ".join(pairs.pretty(p) for p in E6["pairs"]) or "— (বাছাই করোনি)"
    ms = " ".join(":%02d" % m for m in sorted(E6["minutes"])) or "— (বাছাই করোনি)"
    return ("🧮 ইঞ্জিন ৬ — র‍্যাংকড মিনিট চার্ট\n\n"
            "ইঞ্জিন ৩-এর মতোই চলে, শুধু PDF আলাদা: মিনিট টাইম-সিরিয়ালে নয়। প্রতি মোডে (নন-MTG, MTG1, MTG2, MTG3) আগে গ্রিন চার্ট, তারপর রেড চার্ট, আর একদিনের ব্যাক-টু-ব্যাক লস যে মিনিটে সবচেয়ে কম সেটা সবার আগে।\n\n"
            "⚙️ এখনকার সেটিং:\n• টাইম ফ্রেম: %d মিনিট\n• সময়কাল: %s\n• আউটপুট: %s\n• MTG (যেগুলো বাছা): %s\n• পেয়ার: %s\n• মিনিট: %s\n\n"
            "পেয়ার ও মিনিট বাছাই করে ▶️ চালাও চাপো। (/engine6 USDJPY EURJPY লিখলে পেয়ার আগে থেকেই বাছা হবে)" % (
                E6["tf"], e3_label(E6["months"]), E3_OUT[E6["out"]], (" + ".join(E3_MTG[v] for v in sorted(E6["mtg"])) or "— (বাছাই করোনি)"), ps, ms))


@with_market("e6", E6)
def e6_kb():
    def tick(on, label):
        return ("✅ " if on else "") + label
    if E6["page"] == "pairs":
        rows, cur = [], []
        for p in pairs.plist(E6.get("mkt")):
            cur.append(Btn(tick(p in E6["pairs"], pairs.pretty(p)), callback_data="e6:tp:%s" % p))
            if len(cur) == 3:
                rows.append(cur)
                cur = []
        if cur:
            rows.append(cur)
        rows.append([Btn("সব পেয়ার", callback_data="e6:pall:0"), Btn("পরিষ্কার", callback_data="e6:pclr:0"), Btn("⬅️ ফিরে", callback_data="e6:pg:main")])
        return Markup(rows)
    if E6["page"] == "minutes":
        rows, cur = [], []
        for m in range(0, 60, E6["tf"]):
            cur.append(Btn(tick(m in E6["minutes"], "%02d" % m), callback_data="e6:tm:%d" % m))
            if len(cur) == 6:
                rows.append(cur)
                cur = []
        if cur:
            rows.append(cur)
        rows.append([Btn("সব মিনিট", callback_data="e6:mall:0"), Btn("পরিষ্কার", callback_data="e6:mclr:0"), Btn("⬅️ ফিরে", callback_data="e6:pg:main")])
        return Markup(rows)
    return Markup([
        [Btn(tick(E6["tf"] == v, "%d মিনিট" % v), callback_data="e6:tf:%d" % v) for v in (1, 3, 5)],
        [Btn(tick(E6["months"] == v, "%dM" % v), callback_data="e6:mo:%d" % v) for v in E3_PRESETS]
        + [Btn(tick(E6["months"] not in E3_PRESETS, "✏️ " + e3_label(E6["months"]) if E6["months"] not in E3_PRESETS else "✏️"), callback_data="e6:mo:custom")],
        [Btn(tick(v in E6["mtg"], lb), callback_data="e6:mtg:%d" % v) for v, lb in E3_MTG.items()],
        [Btn(tick(E6["out"] == v, lb), callback_data="e6:out:%s" % v) for v, lb in E3_OUT.items()],
        [Btn("💱 পেয়ার (%d)" % len(E6["pairs"]), callback_data="e6:pg:pairs"), Btn("⏱ মিনিট (%d)" % len(E6["minutes"]), callback_data="e6:pg:minutes")],
        [Btn("▶️ চালাও", callback_data="e6:run:0")]])


async def e6_job(chat_id, prog, st):
    async def progress(t):
        try:
            await prog.edit_text(t)
        except BadRequest:
            pass
    _miss = data_missing(st["pairs"])
    if _miss:
        return await progress("❌ " + _miss)
    days = engine6.engine3.period_days(st["months"])
    stamp = dt.datetime.now(pairs.BDT).strftime("%Y%m%d_%H%M")
    missing = []
    try:
        async with SCAN_LOCK:       # same lock as /scan and /engine2 (Render's small RAM)
            for i, pair in enumerate(st["pairs"]):
                await progress("⏳ ইঞ্জিন ৬: %d/%d • %s" % (i + 1, len(st["pairs"]), pairs.pretty(pair)))
                now = int(time.time())
                ts, o, c = await asyncio.to_thread(source.load_oc, pair, now - (days + 10) * 86400, now + 86400)
                res = await asyncio.to_thread(engine6.analyze, pair, ts, o, c, st["tf"], st["months"], st["minutes"])
                if res is None:
                    missing.append(pairs.pretty(pair))
                    continue
                tag = "%s_M%d_%s" % (pair, st["tf"], stamp)
                head = "📊 %s • %d মিনিট • %s • %d ট্রেডিং-দিন (%s → %s)" % (
                    pairs.pretty(pair), st["tf"], e3_label(st["months"]), len(res["days"]),
                    engine6.engine3.day_date(res["d0"], res["days"][0]), engine6.engine3.day_date(res["d0"], res["days"][-1]))
                if st["out"] in ("PDF", "BOTH"):
                    await progress("⏳ PDF বানাচ্ছি: %s" % pairs.pretty(pair))
                    bio = await asyncio.to_thread(engine6.make_pdf, res, st["mtg"])
                    bio.name = "engine6_%s.pdf" % tag
                    await APP.bot.send_document(chat_id, bio, caption=head[:1000])
                if st["out"] in ("CSV", "BOTH"):
                    g, s = await asyncio.to_thread(engine6.make_csv, res, st["mtg"])
                    await APP.bot.send_document(chat_id, io.BytesIO(g), filename="engine6_grid_%s.csv" % tag, caption="G/R গ্রিড (প্রতি দিন × ঘণ্টা × মিনিট)")
                    await APP.bot.send_document(chat_id, io.BytesIO(s), filename="engine6_ranked_%s.csv" % tag, caption="র‍্যাংকড সামারি (একদিনের কম B2B লস আগে)")
    except Exception as e:  # noqa
        log.exception("engine6 failed")
        return await progress("❌ ইঞ্জিন ৬ হয়নি: %s" % e)
    try:
        await prog.delete()
    except Exception:  # noqa
        pass
    if missing:
        await send(chat_id, "ডেটা নেই/কম: %s" % ", ".join(missing))
    await send(chat_id, "✅ ইঞ্জিন ৬ শেষ।")


async def cmd_engine6(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return await deny(update)
    only = [p for p in (pairs.norm(t) for a in (ctx.args or []) for t in a.replace(",", " ").split()) if p]
    if only:
        E6["pairs"] = list(dict.fromkeys(only))
        E6["mkt"] = "otc" if pairs.is_otc(only[0]) else "real"
    E6["page"] = "main"
    E6["wait"] = False
    E8["wait"] = False
    E10["wait"] = False
    E11["wait"] = False
    E9["wait"] = False
    E3["wait"] = False
    await update.effective_message.reply_text(style.fancy(e6_text()), reply_markup=e6_kb(), parse_mode="HTML")


async def on_e6_cb(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    if not allowed(update):
        return await q.answer("অনুমতি নেই", show_alert=True)
    _, key, val = q.data.split(":", 2)
    if key == "run":
        if not E6["pairs"] or not E6["minutes"]:
            return await q.answer("আগে অন্তত একটা পেয়ার আর একটা মিনিট বাছো", show_alert=True)
        if not E6["mtg"]:
            return await q.answer("অন্তত একটা MTG অপশন বাছো (নন-MTG / MTG1 / MTG2 / MTG3)", show_alert=True)
        if SCAN_LOCK.locked():
            return await q.answer("একটা স্ক্যান চলছে, শেষ হলে চাপো।", show_alert=True)
        await q.answer("শুরু হচ্ছে…")
        prog = await q.message.reply_text("⏳ ইঞ্জিন ৬ শুরু…")
        st = dict(E6, pairs=list(E6["pairs"]), minutes=sorted(E6["minutes"]), mtg=sorted(E6["mtg"]))
        ctx.application.bot_data["e6_job"] = asyncio.create_task(e6_job(q.message.chat_id, prog, st))
        return
    await q.answer()
    if key == "mk":
        E6["mkt"] = "otc" if val == "otc" else "real"
        E6["pairs"] = []
        E6["page"] = "main"
    elif key == "pg":
        E6["page"] = val
    elif key == "tf":
        E6["tf"] = int(val)
        E6["minutes"] = [m for m in E6["minutes"] if m % E6["tf"] == 0]
    elif key == "mo":
        if val == "custom":
            E6["wait"] = True
            E3["wait"] = False
            E8["wait"] = False
            E10["wait"] = False
            E11["wait"] = False
            E9["wait"] = False
            await tidy.ask(q, E6, 
                "✏️ কত দিনের ব্যাক-টেস্ট চাও লেখো:\n• মাস: 7 অথবা 7M\n• দিন: 45D\n• বছর: 1Y\n(সর্বোচ্চ %d দিন)" % E3_MAX_DAYS)
            return
        E6["wait"] = False
        E8["wait"] = False
        E10["wait"] = False
        E11["wait"] = False
        E9["wait"] = False
        E6["months"] = int(val)
    elif key == "out":
        E6["out"] = val
    elif key == "mtg":
        v = int(val)
        E6["mtg"] = [x for x in E6["mtg"] if x != v] if v in E6["mtg"] else sorted(E6["mtg"] + [v])
    elif key == "tp":
        E6["pairs"] = [p for p in E6["pairs"] if p != val] if val in E6["pairs"] else E6["pairs"] + [val]
    elif key == "pall":
        E6["pairs"] = list(pairs.plist(E6.get("mkt")))
    elif key == "pclr":
        E6["pairs"] = []
    elif key == "tm":
        m = int(val)
        E6["minutes"] = [x for x in E6["minutes"] if x != m] if m in E6["minutes"] else E6["minutes"] + [m]
    elif key == "mall":
        E6["minutes"] = list(range(0, 60, E6["tf"]))
    elif key == "mclr":
        E6["minutes"] = []
    try:
        await q.edit_message_text(style.fancy(e6_text()), reply_markup=e6_kb(), parse_mode="HTML")
    except BadRequest:
        pass


async def on_e6_text(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    """Reply to the ✏️ custom-period prompt of /engine6 (called from on_e3_text)."""
    months = e3_parse_period(update.effective_message.text or "")
    if months is None:
        return await tidy.err(update.effective_message, E6, "বুঝিনি। এভাবে লেখো: 7 / 7M / 45D / 1Y (১–%d দিনের মধ্যে)" % E3_MAX_DAYS)
    E6["months"] = months
    E6["wait"] = False
    E8["wait"] = False
    E10["wait"] = False
    E11["wait"] = False
    E9["wait"] = False
    E6["page"] = "main"
    await tidy.finish(update.effective_message, E6, style.fancy(e6_text()), e6_kb(), "HTML")




# ---------------------------------------------------------------- /engine8  (Engine 6's lowest-B2B minutes, sent as plain Telegram text instead of a PDF)
E8 = dict(mkt="real", tf=1, months=3, mtg=[1], pairs=[], minutes=[], page="main", wait=False)


def e8_tick(on, label):
    return ("✅ " if on else "") + label


@with_market_text(E8, "e8")
def e8_text():
    ps = ", ".join(pairs.pretty(p) for p in E8["pairs"]) or "— (বাছাই করোনি)"
    ms = " ".join(":%02d" % m for m in sorted(E8["minutes"])) or "— (বাছাই করোনি)"
    return ("📝 ইঞ্জিন ৮ — সর্বনিম্ন B2B লসের মিনিট (টেক্সটে)\n\n"
            "হিসাব ইঞ্জিন ৬-এর হুবহু একই, শুধু PDF নয়: টেলিগ্রামে লেখা আকারে আসবে। 🟢 গ্রিনের নিচে গ্রিনের সবচেয়ে কম লসের মিনিটগুলো, 🔴 রেডের নিচে রেডের সবচেয়ে কম লসের মিনিটগুলো।\n\n"
            "⚙️ এখনকার সেটিং:\n• টাইম ফ্রেম: %d মিনিট\n• সময়কাল: %s\n• MTG (যেগুলো বাছা): %s\n• পেয়ার: %s\n• মিনিট: %s\n\n"
            "পেয়ার ও মিনিট বাছাই করে ▶️ চালাও চাপো। (/engine8 USDJPY EURJPY লিখলে পেয়ার আগে থেকেই বাছা হবে)" % (
                E8["tf"], e3_label(E8["months"]), (" + ".join(E3_MTG[v] for v in sorted(E8["mtg"])) or "— (বাছাই করোনি)"), ps, ms))


@with_market("e8", E8)
def e8_kb():
    tick = e8_tick
    if E8["page"] == "pairs":
        rows, cur = [], []
        for p in pairs.plist(E8.get("mkt")):
            cur.append(Btn(tick(p in E8["pairs"], pairs.pretty(p)), callback_data="e8:tp:%s" % p))
            if len(cur) == 3:
                rows.append(cur)
                cur = []
        if cur:
            rows.append(cur)
        rows.append([Btn("সব পেয়ার", callback_data="e8:pall:0"), Btn("পরিষ্কার", callback_data="e8:pclr:0"), Btn("⬅️ ফিরে", callback_data="e8:pg:main")])
        return Markup(rows)
    if E8["page"] == "minutes":
        rows, cur = [], []
        for m in range(0, 60, E8["tf"]):
            cur.append(Btn(tick(m in E8["minutes"], "%02d" % m), callback_data="e8:tm:%d" % m))
            if len(cur) == 6:
                rows.append(cur)
                cur = []
        if cur:
            rows.append(cur)
        rows.append([Btn("সব মিনিট", callback_data="e8:mall:0"), Btn("পরিষ্কার", callback_data="e8:mclr:0"), Btn("⬅️ ফিরে", callback_data="e8:pg:main")])
        return Markup(rows)
    return Markup([
        [Btn(tick(E8["tf"] == v, "%d মিনিট" % v), callback_data="e8:tf:%d" % v) for v in (1, 3, 5)],
        [Btn(tick(E8["months"] == v, "%dM" % v), callback_data="e8:mo:%d" % v) for v in E3_PRESETS]
        + [Btn(tick(E8["months"] not in E3_PRESETS, "✏️ " + e3_label(E8["months"]) if E8["months"] not in E3_PRESETS else "✏️"), callback_data="e8:mo:custom")],
        [Btn(tick(v in E8["mtg"], lb), callback_data="e8:mtg:%d" % v) for v, lb in E3_MTG.items()],
        [Btn("💱 পেয়ার (%d)" % len(E8["pairs"]), callback_data="e8:pg:pairs"), Btn("⏱ মিনিট (%d)" % len(E8["minutes"]), callback_data="e8:pg:minutes")],
        [Btn("▶️ চালাও", callback_data="e8:run:0")]])


async def e8_job(chat_id, prog, st):
    async def progress(t):
        try:
            await prog.edit_text(t)
        except RetryAfter:
            pass                        # skip this progress update, the flood limit is busy with the real messages
        except BadRequest:
            pass
        except Exception:  # noqa
            pass
    _miss = data_missing(st["pairs"])
    if _miss:
        return await progress("❌ " + _miss)
    days = engine8.engine3.period_days(st["months"])
    plist = list(st["pairs"])
    total, sent_any = len(plist), False
    missing = []
    gate = asyncio.Semaphore(3)         # 3 pairs download + calculate at the same time (the wait is the database, not the CPU)

    async def one(pair):
        """Load + calculate one pair -> list of message texts (None when there is not enough data)."""
        async with gate:
            now = int(time.time())
            ts, o, c = await asyncio.to_thread(source.load_oc, pair, now - (days + 10) * 86400, now + 86400)
            res = await asyncio.to_thread(engine8.analyze, pair, ts, o, c, st["tf"], st["months"], st["minutes"])
            del ts, o, c
            if res is None:
                return None
            head = "📊 %s • %d মিনিট • %s • %d ট্রেডিং-দিন (%s → %s)" % (
                pairs.pretty(pair), st["tf"], e3_label(st["months"]), len(res["days"]),
                engine8.engine3.day_date(res["d0"], res["days"][0]), engine8.engine3.day_date(res["d0"], res["days"][-1]))
            texts = engine8.messages(head, engine8.collect(res, st["mtg"]), E3_MTG)
            del res
            return texts

    tasks = []
    try:
        async with SCAN_LOCK:       # same lock as /scan and /engine2 (Render's small RAM)
            await progress("⏳ ইঞ্জিন ৮: %d টা পেয়ার হিসাব হচ্ছে…" % total)
            tasks = [asyncio.create_task(one(p)) for p in plist]
            for i, (pair, tk) in enumerate(zip(plist, tasks)):
                texts = await tk
                if texts is None:
                    missing.append(pairs.pretty(pair))
                else:
                    for t in texts:             # send this pair NOW, don't wait for the others
                        await send(chat_id, t)
                    sent_any = True
                await progress("⏳ ইঞ্জিন ৮: %d/%d পেয়ার শেষ" % (i + 1, total))
    except Exception as e:  # noqa
        log.exception("engine8 failed")
        for tk in tasks:
            tk.cancel()
        return await progress("❌ ইঞ্জিন ৮ হয়নি: %s" % e)
    try:
        await prog.delete()
    except Exception:  # noqa
        pass
    if missing:
        await send(chat_id, "ডেটা নেই/কম: %s" % ", ".join(missing))
    if not sent_any:
        await send(chat_id, "❌ ইঞ্জিন ৮: কোনো পেয়ারের ডেটা পাওয়া যায়নি।")


async def cmd_engine8(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return await deny(update)
    only = [p for p in (pairs.norm(t) for a in (ctx.args or []) for t in a.replace(",", " ").split()) if p]
    if only:
        E8["pairs"] = list(dict.fromkeys(only))
        E8["mkt"] = "otc" if pairs.is_otc(only[0]) else "real"
    E8["page"] = "main"
    E3["wait"] = False
    E6["wait"] = False
    E8["wait"] = False
    E10["wait"] = False
    E11["wait"] = False
    E9["wait"] = False
    await update.effective_message.reply_text(style.fancy(e8_text()), reply_markup=e8_kb(), parse_mode="HTML")


async def on_e8_cb(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    if not allowed(update):
        return await q.answer("অনুমতি নেই", show_alert=True)
    parts = q.data.split(":")
    key, val = parts[1], parts[2]
    if key == "run":
        if not E8["pairs"] or not E8["minutes"]:
            return await q.answer("আগে অন্তত একটা পেয়ার আর একটা মিনিট বাছো", show_alert=True)
        if not E8["mtg"]:
            return await q.answer("অন্তত একটা MTG অপশন বাছো (নন-MTG / MTG1 / MTG2 / MTG3)", show_alert=True)
        if SCAN_LOCK.locked():
            return await q.answer("একটা স্ক্যান চলছে, শেষ হলে চাপো।", show_alert=True)
        await q.answer("শুরু হচ্ছে…")
        prog = await q.message.reply_text("⏳ ইঞ্জিন ৮ শুরু…")
        st = dict(E8, pairs=list(E8["pairs"]), minutes=sorted(E8["minutes"]), mtg=sorted(E8["mtg"]))
        ctx.application.bot_data["e8_job"] = asyncio.create_task(e8_job(q.message.chat_id, prog, st))
        return
    await q.answer()
    if key == "mk":
        E8["mkt"] = "otc" if val == "otc" else "real"
        E8["pairs"] = []
        E8["page"] = "main"
    elif key == "pg":
        E8["page"] = val
    elif key == "tf":
        E8["tf"] = int(val)
        E8["minutes"] = [m for m in E8["minutes"] if m % E8["tf"] == 0]
    elif key == "mo":
        if val == "custom":
            E8["wait"] = True
            E3["wait"] = False
            E6["wait"] = False
            await tidy.ask(q, E8, 
                "✏️ কত দিনের ব্যাক-টেস্ট চাও লেখো:\n• মাস: 7 অথবা 7M\n• দিন: 45D\n• বছর: 1Y\n(সর্বোচ্চ %d দিন)" % E3_MAX_DAYS)
            return
        E8["wait"] = False
        E10["wait"] = False
        E11["wait"] = False
        E9["wait"] = False
        E8["months"] = int(val)
    elif key == "mtg":
        v = int(val)
        E8["mtg"] = [x for x in E8["mtg"] if x != v] if v in E8["mtg"] else sorted(E8["mtg"] + [v])
    elif key == "tp":
        E8["pairs"] = [p for p in E8["pairs"] if p != val] if val in E8["pairs"] else E8["pairs"] + [val]
    elif key == "pall":
        E8["pairs"] = list(pairs.plist(E8.get("mkt")))
    elif key == "pclr":
        E8["pairs"] = []
    elif key == "tm":
        m = int(val)
        E8["minutes"] = [x for x in E8["minutes"] if x != m] if m in E8["minutes"] else E8["minutes"] + [m]
    elif key == "mall":
        E8["minutes"] = list(range(0, 60, E8["tf"]))
    elif key == "mclr":
        E8["minutes"] = []
    try:
        await q.edit_message_text(style.fancy(e8_text()), reply_markup=e8_kb(), parse_mode="HTML")
    except BadRequest:
        pass


async def on_e8_text(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    """Reply to the ✏️ custom-period prompt of /engine8 (called from on_e3_text)."""
    months = e3_parse_period(update.effective_message.text or "")
    if months is None:
        return await tidy.err(update.effective_message, E8, "বুঝিনি। এভাবে লেখো: 7 / 7M / 45D / 1Y (১–%d দিনের মধ্যে)" % E3_MAX_DAYS)
    E8["months"] = months
    E8["wait"] = False
    E10["wait"] = False
    E11["wait"] = False
    E9["wait"] = False
    E8["page"] = "main"
    await tidy.finish(update.effective_message, E8, style.fancy(e8_text()), e8_kb(), "HTML")


# ---------------------------------------------------------------- /engine9  (Engine 8's lowest-B2B minutes -> straight into Engine 4's loss-streak signals, as text)
E9 = dict(mkt="real", tf=1, months=4, mtg=[1], n=3, scope="day", mode="exact", pairs=[], page="main", wait=False)   # wait: False | "months" | "tf"
E9_TF_PRESETS = (1, 3, 5)


@with_market_text(E9, "e9")
def e9_text():
    ps = ", ".join(pairs.pretty(p) for p in E9["pairs"]) or "— (বাছাই করোনি)"
    return ("🔗 ইঞ্জিন ৯ — ইঞ্জিন ৮ + ইঞ্জিন ৪\n\n"
            "শুধু পেয়ার বাছো। ইঞ্জিন ৮-এর মতো গ্রিন ও রেডের সর্বনিম্ন B2B লসের মিনিটগুলো নিজেই বের করবে, তারপর ওই মিনিটগুলো নিজে থেকেই "
            "ইঞ্জিন ৪-এর ব্যাক-টু-ব্যাক লসের পর সিগন্যাল হিসাবে চালাবে (গ্রিনের মিনিটে গ্রিন, রেডের মিনিটে রেড)। রেজাল্ট টেক্সটে আসবে।\n\n"
            "⚙️ এখনকার সেটিং:\n• টাইম ফ্রেম: %d মিনিট\n• সময়কাল: %s\n• MTG: %s\n• ব্যাক-টু-ব্যাক লস: %d টা (%s)\n• গণনা: %s\n• পেয়ার: %s\n• ডোজি: উইন হিসেবে গোনা হয়\n\n"
            "পেয়ার বাছাই করে ▶️ চালাও চাপো। (/engine9 USDJPY EURJPY লিখলে পেয়ার আগে থেকেই বাছা হবে)" % (
                E9["tf"], e3_label(E9["months"]), (" + ".join(E3_MTG[v] for v in sorted(E9["mtg"])) or "— (বাছাই করোনি)"), E9["n"], E4_MODE[E9["mode"]], E4_SCOPE[E9["scope"]], ps))


@with_market("e9", E9)
def e9_kb():
    tick = e8_tick
    if E9["page"] == "pairs":
        rows, cur = [], []
        for p in pairs.plist(E9.get("mkt")):
            cur.append(Btn(tick(p in E9["pairs"], pairs.pretty(p)), callback_data="e9:tp:%s" % p))
            if len(cur) == 3:
                rows.append(cur)
                cur = []
        if cur:
            rows.append(cur)
        rows.append([Btn("সব পেয়ার", callback_data="e9:pall:0"), Btn("পরিষ্কার", callback_data="e9:pclr:0"), Btn("⬅️ ফিরে", callback_data="e9:pg:main")])
        return Markup(rows)
    return Markup([
        [Btn(tick(E9["tf"] == v, "%d মিনিট" % v), callback_data="e9:tf:%d" % v) for v in E9_TF_PRESETS]
        + [Btn(tick(E9["tf"] not in E9_TF_PRESETS, "✏️ %d মিনিট" % E9["tf"] if E9["tf"] not in E9_TF_PRESETS else "✏️"), callback_data="e9:tf:custom")],
        [Btn(tick(E9["months"] == v, "%dM" % v), callback_data="e9:mo:%d" % v) for v in E3_PRESETS]
        + [Btn(tick(E9["months"] not in E3_PRESETS, "✏️ " + e3_label(E9["months"]) if E9["months"] not in E3_PRESETS else "✏️"), callback_data="e9:mo:custom")],
        [Btn(tick(v in E9["mtg"], lb), callback_data="e9:mtg:%d" % v) for v, lb in E3_MTG.items()],
        [Btn(tick(E9["n"] == v, "লস %d" % v), callback_data="e9:n:%d" % v) for v in range(1, 7)],
        [Btn(tick(E9["scope"] == v, lb), callback_data="e9:sc:%s" % v) for v, lb in E4_SCOPE.items()]
        + [Btn(tick(E9["mode"] == v, lb), callback_data="e9:md:%s" % v) for v, lb in E4_MODE.items()],
        [Btn("💱 পেয়ার (%d)" % len(E9["pairs"]), callback_data="e9:pg:pairs")],
        [Btn("▶️ চালাও", callback_data="e9:run:0")]])


async def e9_job(chat_id, prog, st):
    async def progress(t):
        try:
            await prog.edit_text(t)
        except BadRequest:
            pass
    _miss = data_missing(st["pairs"])
    if _miss:
        return await progress("❌ " + _miss)
    days = engine9.engine3.period_days(st["months"])
    plist = list(st["pairs"])
    total, sent_any = len(plist), False
    missing = []
    gate = asyncio.Semaphore(3)         # 3 pairs download + calculate at the same time

    async def one(pair):
        async with gate:
            now = int(time.time())
            ts, o, c = await asyncio.to_thread(source.load_oc, pair, now - (days + 10) * 86400, now + 86400)
            res = await asyncio.to_thread(engine9.analyze, pair, ts, o, c, st["tf"], st["months"], st["mtg"], st["n"],
                                          st["scope"], st["mode"] == "atleast")
            del ts, o, c
            if res is None:
                return None
            head = "🔗 %s • %d মিনিট • %s • %d ট্রেডিং-দিন (%s → %s)" % (
                pairs.pretty(pair), st["tf"], e3_label(st["months"]), len(res["days"]),
                engine9.engine3.day_date(res["d0"], res["days"][0]), engine9.engine3.day_date(res["d0"], res["days"][-1]))
            texts = engine9.messages(head, res, E3_MTG, E4_SCOPE[st["scope"]])
            del res
            return texts

    tasks = []
    try:
        async with SCAN_LOCK:
            await progress("⏳ ইঞ্জিন ৯: %d টা পেয়ার হিসাব হচ্ছে…" % total)
            tasks = [asyncio.create_task(one(p)) for p in plist]
            for i, (pair, tk) in enumerate(zip(plist, tasks)):
                texts = await tk
                if texts is None:
                    missing.append(pairs.pretty(pair))
                else:
                    for t in texts:
                        await APP.bot.send_message(chat_id, t)
                    sent_any = True
                await progress("⏳ ইঞ্জিন ৯: %d/%d পেয়ার শেষ" % (i + 1, total))
    except Exception as e:  # noqa
        log.exception("engine9 failed")
        for tk in tasks:
            tk.cancel()
        return await progress("❌ ইঞ্জিন ৯ হয়নি: %s" % e)
    try:
        await prog.delete()
    except Exception:  # noqa
        pass
    if missing:
        await send(chat_id, "ডেটা নেই/কম: %s" % ", ".join(missing))
    if not sent_any:
        await send(chat_id, "❌ ইঞ্জিন ৯: কোনো পেয়ারের ডেটা পাওয়া যায়নি।")


async def cmd_engine9(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return await deny(update)
    only = [p for p in (pairs.norm(t) for a in (ctx.args or []) for t in a.replace(",", " ").split()) if p]
    if only:
        E9["pairs"] = list(dict.fromkeys(only))
        E9["mkt"] = "otc" if pairs.is_otc(only[0]) else "real"
    E9["page"] = "main"
    E3["wait"] = False
    E6["wait"] = False
    E8["wait"] = False
    E10["wait"] = False
    E11["wait"] = False
    E9["wait"] = False
    await update.effective_message.reply_text(style.fancy(e9_text()), reply_markup=e9_kb(), parse_mode="HTML")


async def on_e9_cb(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    if not allowed(update):
        return await q.answer("অনুমতি নেই", show_alert=True)
    parts = q.data.split(":")
    key, val = parts[1], parts[2]
    if key == "run":
        if not E9["pairs"]:
            return await q.answer("আগে অন্তত একটা পেয়ার বাছো", show_alert=True)
        if not E9["mtg"]:
            return await q.answer("অন্তত একটা MTG অপশন বাছো (নন-MTG / MTG1 / MTG2 / MTG3)", show_alert=True)
        if SCAN_LOCK.locked():
            return await q.answer("একটা স্ক্যান চলছে, শেষ হলে চাপো।", show_alert=True)
        await q.answer("শুরু হচ্ছে…")
        prog = await q.message.reply_text("⏳ ইঞ্জিন ৯ শুরু…")
        st = dict(E9, pairs=list(E9["pairs"]), mtg=sorted(E9["mtg"]))
        ctx.application.bot_data["e9_job"] = asyncio.create_task(e9_job(q.message.chat_id, prog, st))
        return
    await q.answer()
    if key == "mk":
        E9["mkt"] = "otc" if val == "otc" else "real"
        E9["pairs"] = []
        E9["page"] = "main"
    elif key == "pg":
        E9["page"] = val
    elif key == "tf":
        if val == "custom":
            E9["wait"] = "tf"
            E3["wait"] = False
            E6["wait"] = False
            E8["wait"] = False
            E10["wait"] = False
            E11["wait"] = False
            await tidy.ask(q, E9, "✏️ টাইম ফ্রেম কত মিনিট চাও লেখো (যেমন: 2, 3, 4, 5, 10, 15)।\nসংখ্যাটা ৬০-কে ভাগ করতে পারে এমন হতে হবে।")
            return
        E9["wait"] = False
        E9["tf"] = int(val)
    elif key == "mo":
        if val == "custom":
            E9["wait"] = "months"
            E3["wait"] = False
            E6["wait"] = False
            E8["wait"] = False
            E10["wait"] = False
            E11["wait"] = False
            await tidy.ask(q, E9, 
                "✏️ কত দিনের ব্যাক-টেস্ট চাও লেখো:\n• মাস: 7 অথবা 7M\n• দিন: 45D\n• বছর: 1Y\n(সর্বোচ্চ %d দিন)" % E3_MAX_DAYS)
            return
        E9["wait"] = False
        E9["months"] = int(val)
    elif key == "mtg":
        v = int(val)
        E9["mtg"] = [x for x in E9["mtg"] if x != v] if v in E9["mtg"] else sorted(E9["mtg"] + [v])
    elif key == "n":
        E9["n"] = int(val)
    elif key == "sc":
        E9["scope"] = val
    elif key == "md":
        E9["mode"] = val
    elif key == "tp":
        E9["pairs"] = [p for p in E9["pairs"] if p != val] if val in E9["pairs"] else E9["pairs"] + [val]
    elif key == "pall":
        E9["pairs"] = list(pairs.plist(E9.get("mkt")))
    elif key == "pclr":
        E9["pairs"] = []
    try:
        await q.edit_message_text(style.fancy(e9_text()), reply_markup=e9_kb(), parse_mode="HTML")
    except BadRequest:
        pass


async def on_e9_text(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    """Reply to the ✏️ custom prompts of /engine9: period (E9['wait'] == 'months') or time frame ('tf'); called from on_e3_text."""
    txt = (update.effective_message.text or "").strip()
    if E9["wait"] == "tf":
        t = txt.translate(str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")).lower().replace("মিনিট", "").replace("min", "").replace("m", "").strip()
        if not t.isdigit() or not (1 <= int(t) <= 30) or 60 % int(t):
            return await tidy.err(update.effective_message, E9, "বুঝিনি। এমন একটা সংখ্যা লেখো যেটা ৬০-কে ভাগ করে: 1, 2, 3, 4, 5, 6, 10, 12, 15, 20, 30")
        E9["tf"] = int(t)
    else:
        months = e3_parse_period(txt)
        if months is None:
            return await tidy.err(update.effective_message, E9, "বুঝিনি। এভাবে লেখো: 7 / 7M / 45D / 1Y (১–%d দিনের মধ্যে)" % E3_MAX_DAYS)
        E9["months"] = months
    E9["wait"] = False
    E9["page"] = "main"
    await tidy.finish(update.effective_message, E9, style.fancy(e9_text()), e9_kb(), "HTML")


# ---------------------------------------------------------------- /engine10  (Signal Radar: Engine 9's 100% slots -> live UP/DOWN alerts)
E10 = dict(mkt="real", tf=1, months=4, mtg=[1], n=3, mode="exact", minsig=3, pdf=False, csv=False, pairs=[], page="main", wait=False)   # wait: False | "months" | "tf" | "minsig"
E10_TF_PRESETS = (1, 3, 5)
E10_MINSIG_PRESETS = (1, 3, 5)


@with_market_text(E10, "e10")
def e10_text():
    ps = ", ".join(pairs.pretty(p) for p in E10["pairs"]) or "— (বাছাই করোনি)"
    st, cf = radar.state(), radar.cfg()
    on = "চালু ✅" if cf["on"] else "বন্ধ ⏸"
    if st["rules"]:
        when = dt.datetime.fromtimestamp(st["built_at"], pairs.BDT).strftime("%d %b %H:%M")
        w, l, u, o = radar.tally(live.day_start(time.time()))
        radar_line = "📡 রাডার: %s • তালিকায় %d স্লট (বানানো %s) • আজ ✅ %d ❌ %d" % (on, len(st["rules"]), when, w, l)
    else:
        radar_line = "📡 রাডার: %s • তালিকা এখনও বানানো হয়নি" % on
    files = " + ".join(x for x, f in (("PDF", E10["pdf"]), ("CSV", E10["csv"])) if f) or "শুধু টেক্সট"
    mtg = " + ".join(E3_MTG[v] for v in sorted(E10["mtg"])) or "— (বাছাই করোনি)"
    lines = [
        "🎯 ইঞ্জিন ১০ — সিগন্যাল রাডার", "",
        "ইঞ্জিন ৯-এর হিসাবে যে মিনিটে উইন ১০০%% (কমপক্ষে %d টা সিগন্যালসহ), সেগুলো রাডার তালিকায় যায়। লাইভে ওই মিনিটের আগের ঘণ্টাগুলোতে পরপর %d লস গেলে পরের ঘণ্টার স্লটের ৪৫ সেকেন্ড আগে UP/DOWN সিগন্যাল আসে, তারপর WIN/LOSS রেজাল্ট।" % (E10["minsig"], E10["n"]), "",
        "⚙️ সেটিং:",
        "• টাইম ফ্রেম: %d মিনিট" % E10["tf"],
        "• সময়কাল: %s" % e3_label(E10["months"]),
        "• MTG: %s" % mtg,
        "• ব্যাক-টু-ব্যাক লস: %d টা (%s)" % (E10["n"], E4_MODE[E10["mode"]]),
        "• ন্যূনতম সিগন্যাল: %d" % E10["minsig"],
        "• ফাইল (টেক্সটের সাথে): %s" % files,
        "• পেয়ার: %s" % ps, "",
        radar_line,
        "(তালিকা প্রতিদিন ১১:৩০-এর পর নিজে নতুন হয়, রাডার চালু থাকলে)"]
    return "\n".join(lines)


@with_market("e10", E10)
def e10_kb():
    tick = e8_tick
    if E10["page"] == "pairs":
        rows, cur = [], []
        for p in pairs.plist(E10.get("mkt")):
            cur.append(Btn(tick(p in E10["pairs"], pairs.pretty(p)), callback_data="e10:tp:%s" % p))
            if len(cur) == 3:
                rows.append(cur)
                cur = []
        if cur:
            rows.append(cur)
        rows.append([Btn("সব পেয়ার", callback_data="e10:pall:0"), Btn("পরিষ্কার", callback_data="e10:pclr:0"), Btn("⬅️ ফিরে", callback_data="e10:pg:main")])
        return Markup(rows)
    on = radar.cfg()["on"]
    return Markup([
        [Btn(tick(E10["tf"] == v, "%d মিনিট" % v), callback_data="e10:tf:%d" % v) for v in E10_TF_PRESETS]
        + [Btn(tick(E10["tf"] not in E10_TF_PRESETS, "✏️ %d মিনিট" % E10["tf"] if E10["tf"] not in E10_TF_PRESETS else "✏️"), callback_data="e10:tf:custom")],
        [Btn(tick(E10["months"] == v, "%dM" % v), callback_data="e10:mo:%d" % v) for v in E3_PRESETS]
        + [Btn(tick(E10["months"] not in E3_PRESETS, "✏️ " + e3_label(E10["months"]) if E10["months"] not in E3_PRESETS else "✏️"), callback_data="e10:mo:custom")],
        [Btn(tick(v in E10["mtg"], lb), callback_data="e10:mtg:%d" % v) for v, lb in E3_MTG.items()],
        [Btn(tick(E10["n"] == v, "লস %d" % v), callback_data="e10:n:%d" % v) for v in range(1, 7)],
        [Btn(tick(E10["mode"] == v, lb), callback_data="e10:md:%s" % v) for v, lb in E4_MODE.items()],
        [Btn(tick(E10["minsig"] == v, "সি. ≥%d" % v), callback_data="e10:ms:%d" % v) for v in E10_MINSIG_PRESETS]
        + [Btn(tick(E10["minsig"] not in E10_MINSIG_PRESETS, "✏️ সি. ≥%d" % E10["minsig"] if E10["minsig"] not in E10_MINSIG_PRESETS else "✏️"), callback_data="e10:ms:custom")],
        [Btn(tick(E10["pdf"], "📄 PDF"), callback_data="e10:pdf:0"), Btn(tick(E10["csv"], "📊 CSV"), callback_data="e10:csv:0")],
        [Btn("💱 পেয়ার (%d)" % len(E10["pairs"]), callback_data="e10:pg:pairs")],
        [Btn("🔄 তালিকা বানাও", callback_data="e10:build:0"), Btn("📋 তালিকা দেখো", callback_data="e10:show:0")],
        [Btn("⏸ রাডার বন্ধ করো" if on else "📡 রাডার চালু করো", callback_data="e10:tg:0")]])


def e10_settings():
    return dict(tf=E10["tf"], months=E10["months"], months_label=e3_label(E10["months"]), mtg=sorted(E10["mtg"]), n=E10["n"],
                mode=E10["mode"], minsig=E10["minsig"], pdf=E10["pdf"], csv=E10["csv"], pairs=list(E10["pairs"]), mkt=E10.get("mkt", "real"))


async def e10_build(chat_id, prog, st, auto=False):
    """Builds the radar list (Neon is read here, once), saves it, sends the short text (+ PDF / CSV when chosen).
    prog is None for the daily automatic rebuild."""
    async def progress(i, n):
        if prog:
            try:
                await prog.edit_text("⏳ ইঞ্জিন ১০: %d/%d পেয়ার শেষ" % (i, n))
            except BadRequest:
                pass
    async with SCAN_LOCK:
        per = await radar.build(st, progress)
    rules = [r for e in per if e for r in e["rules"]]
    otc = any(pairs.is_otc(p) for p in st["pairs"])
    if not otc:        # OTC has no live candles: its list is only shown/sent, the live radar list (real market) stays untouched
        await radar.set_rules(rules, dict(st))
    if prog:
        try:
            await prog.delete()
        except Exception:  # noqa
            pass
    texts = radar.summary_text(per, st)
    if otc:
        texts[0] = "🧪 OTC মার্কেট (ডাটাবেজ থেকে, লাইভ রাডারে যায়নি)\n\n" + texts[0]
    if auto:
        texts[0] = "🔄 রাডার তালিকা আজকের জন্য নতুন হলো\n\n" + texts[0]
    for t in texts:
        await send(chat_id, t[:4000])
    stamp = dt.datetime.now(pairs.BDT).strftime("%Y%m%d_%H%M")
    try:
        if st.get("pdf"):
            bio = await asyncio.to_thread(radar.radar_report.make_pdf, per, st)
            bio.name = "engine10_radar_%s.pdf" % stamp
            await APP.bot.send_document(chat_id, bio, caption="সিগন্যাল রাডার: সব ডিটেলস (PDF ইংরেজিতে)")
        if st.get("csv"):
            s_, g_ = await asyncio.to_thread(radar.radar_report.make_csv, per, st)
            await APP.bot.send_document(chat_id, io.BytesIO(s_), filename="engine10_slots_%s.csv" % stamp, caption="স্লট সারসংক্ষেপ (রাডারে আছে/নেই + কারণ)")
            await APP.bot.send_document(chat_id, io.BytesIO(g_), filename="engine10_signals_%s.csv" % stamp, caption="প্রতিটা সিগন্যালের তারিখ ও রেজাল্ট")
    except Exception:  # noqa
        log.exception("engine10 report files failed")
        await send(chat_id, "⚠️ তালিকা হয়েছে, কিন্তু PDF/CSV বানাতে সমস্যা হয়েছে।")


async def e10_refresh():
    """Daily automatic rebuild with the saved settings (called by radar.refresh_loop)."""
    chat = radar.cfg()["chat"]
    st = radar.state()["meta"]
    if not chat or not st.get("pairs") or SCAN_LOCK.locked() or not source.enabled():
        return
    await e10_build(chat, None, st, auto=True)


async def cmd_engine10(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return await deny(update)
    only = [p for p in (pairs.norm(t) for a in (ctx.args or []) for t in a.replace(",", " ").split()) if p]
    if only:
        E10["pairs"] = list(dict.fromkeys(only))
        E10["mkt"] = "otc" if pairs.is_otc(only[0]) else "real"
    E10["page"] = "main"
    E3["wait"] = False
    E6["wait"] = False
    E8["wait"] = False
    E9["wait"] = False
    E10["wait"] = False
    E11["wait"] = False
    await update.effective_message.reply_text(style.fancy(e10_text()), reply_markup=e10_kb(), parse_mode="HTML")


async def on_e10_cb(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    if not allowed(update):
        return await q.answer("অনুমতি নেই", show_alert=True)
    parts = q.data.split(":")
    key, val = parts[1], parts[2]
    if key == "build":
        if not E10["pairs"]:
            return await q.answer("আগে অন্তত একটা পেয়ার বাছো", show_alert=True)
        _miss = data_missing(E10["pairs"])
        if _miss:
            return await q.answer(_miss, show_alert=True)
        if not E10["mtg"]:
            return await q.answer("অন্তত একটা MTG অপশন বাছো", show_alert=True)
        if SCAN_LOCK.locked():
            return await q.answer("একটা স্ক্যান চলছে, শেষ হলে চাপো।", show_alert=True)
        await q.answer("শুরু হচ্ছে…")
        prog = await q.message.reply_text("⏳ ইঞ্জিন ১০: তালিকা বানানো শুরু…")

        async def run():
            try:
                await e10_build(q.message.chat_id, prog, e10_settings())
                if radar.cfg()["on"]:
                    await radar.set_cfg(chat=q.message.chat_id)
            except Exception as e:  # noqa
                log.exception("engine10 build failed")
                try:
                    await prog.edit_text("❌ ইঞ্জিন ১০ হয়নি: %s" % e)
                except Exception:  # noqa
                    pass
        ctx.application.bot_data["e10_job"] = asyncio.create_task(run())
        return
    if key == "show":
        await q.answer()
        for t in radar.list_text():
            await q.message.reply_text(t[:4000])
        return
    if key == "tg":
        if not radar.cfg()["on"] and not radar.state()["rules"]:
            return await q.answer("আগে 🔄 তালিকা বানাও", show_alert=True)
        if not radar.cfg()["on"] and not oanda.KEY:
            return await q.answer("OANDA key সেট করা নেই — লাইভ ক্যান্ডেল পাওয়া যাবে না", show_alert=True)
        await radar.set_cfg(on=not radar.cfg()["on"], chat=q.message.chat_id)
        await q.answer("রাডার চালু ✅" if radar.cfg()["on"] else "রাডার বন্ধ ⏸")
    else:
        await q.answer()
    if key == "mk":
        E10["mkt"] = "otc" if val == "otc" else "real"
        E10["pairs"] = []
        E10["page"] = "main"
    elif key == "pg":
        E10["page"] = val
    elif key in ("tf", "mo", "ms") and val == "custom":
        E10["wait"] = {"tf": "tf", "mo": "months", "ms": "minsig"}[key]
        E3["wait"] = False
        E6["wait"] = False
        E8["wait"] = False
        E9["wait"] = False
        ask = {"tf": "✏️ টাইম ফ্রেম কত মিনিট চাও লেখো (যেমন: 2, 3, 4, 5, 10, 15)।\nসংখ্যাটা ৬০-কে ভাগ করতে পারে এমন হতে হবে।",
               "mo": "✏️ কত দিনের ব্যাক-টেস্ট চাও লেখো:\n• মাস: 7 অথবা 7M\n• দিন: 45D\n• বছর: 1Y\n(সর্বোচ্চ %d দিন)" % E3_MAX_DAYS,
               "ms": "✏️ রাডারে ঢুকতে একটা মিনিটে কমপক্ষে কয়টা সিগন্যাল লাগবে লেখো (১ থেকে ৫০)।"}[key]
        await tidy.ask(q, E10, ask)
        return
    elif key == "tf":
        E10["wait"] = False
        E10["tf"] = int(val)
    elif key == "mo":
        E10["wait"] = False
        E10["months"] = int(val)
    elif key == "ms":
        E10["wait"] = False
        E10["minsig"] = int(val)
    elif key in ("pdf", "csv"):
        E10[key] = not E10[key]
    elif key == "mtg":
        v = int(val)
        E10["mtg"] = [x for x in E10["mtg"] if x != v] if v in E10["mtg"] else sorted(E10["mtg"] + [v])
    elif key == "n":
        E10["n"] = int(val)
    elif key == "md":
        E10["mode"] = val
    elif key == "tp":
        E10["pairs"] = [p for p in E10["pairs"] if p != val] if val in E10["pairs"] else E10["pairs"] + [val]
    elif key == "pall":
        E10["pairs"] = list(pairs.plist(E10.get("mkt")))
    elif key == "pclr":
        E10["pairs"] = []
    try:
        await q.edit_message_text(style.fancy(e10_text()), reply_markup=e10_kb(), parse_mode="HTML")
    except BadRequest:
        pass


async def on_e10_text(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    """Reply to a ✏️ prompt of /engine10 (called from on_e3_text): period, time frame or minimum signals."""
    txt = (update.effective_message.text or "").strip().translate(str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789"))
    w = E10["wait"]
    if w == "tf":
        t = txt.lower().replace("মিনিট", "").replace("min", "").replace("m", "").strip()
        if not t.isdigit() or not (1 <= int(t) <= 30) or 60 % int(t):
            return await tidy.err(update.effective_message, E10, "বুঝিনি। এমন একটা সংখ্যা লেখো যেটা ৬০-কে ভাগ করে: 1, 2, 3, 4, 5, 6, 10, 12, 15, 20, 30")
        E10["tf"] = int(t)
    elif w == "minsig":
        if not txt.isdigit() or not (1 <= int(txt) <= 50):
            return await tidy.err(update.effective_message, E10, "বুঝিনি। ১ থেকে ৫০-এর মধ্যে একটা সংখ্যা লেখো।")
        E10["minsig"] = int(txt)
    else:
        months = e3_parse_period(txt)
        if months is None:
            return await tidy.err(update.effective_message, E10, "বুঝিনি। এভাবে লেখো: 7 / 7M / 45D / 1Y (১–%d দিনের মধ্যে)" % E3_MAX_DAYS)
        E10["months"] = months
    E10["wait"] = False
    E10["page"] = "main"
    await tidy.finish(update.effective_message, E10, style.fancy(e10_text()), e10_kb(), "HTML")


# ---------------------------------------------------------------- /engine11  (Engine 10 + where the back-test period ends: DB's last day or a custom date)
# Own state (E11), own radar module (radar11: own list / on-off / alerts) -> Engine 10 stays exactly as it was.
E11 = dict(mkt="real", tf=1, months=4, mtg=[1], n=3, mode="exact", minsig=3, pdf=False, csv=False, pairs=[], page="main", wait=False,
           src="db", end=None)   # wait: False | "months" | "tf" | "minsig" | "date";  src: "db" | "custom";  end: 'YYYY-MM-DD' or None
E11_TF_PRESETS = (1, 3, 5)
E11_MINSIG_PRESETS = (1, 3, 5)


def e11_parse_date(txt):
    """'13' (day of this month, or of last month if still in the future) / '13/11' / '13-11-2026' / '2026-11-13' -> 'YYYY-MM-DD' or None.
    Today (BDT) or any past date is allowed, a future date is not."""
    t = txt.strip().translate(str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789"))
    today = dt.datetime.now(pairs.BDT).date()
    try:
        m = re.fullmatch(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", t)
        if m:
            d = dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        else:
            m = re.fullmatch(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})", t)
            if m:
                d = dt.date(int(m.group(3)), int(m.group(2)), int(m.group(1)))
            else:
                m = re.fullmatch(r"(\d{1,2})[-/.](\d{1,2})", t)
                if m:
                    d = dt.date(today.year, int(m.group(2)), int(m.group(1)))
                    if d > today:
                        d = dt.date(today.year - 1, int(m.group(2)), int(m.group(1)))
                else:
                    m = re.fullmatch(r"(\d{1,2})", t)
                    if not m:
                        return None
                    dn = int(m.group(1))
                    try:
                        d = dt.date(today.year, today.month, dn)
                    except ValueError:                               # e.g. 31 in a 30-day month -> try last month below
                        d = today + dt.timedelta(days=1)
                    if d > today:                                    # e.g. today is the 16th and 20 is typed -> 20th of last month
                        y, mo = (today.year, today.month - 1) if today.month > 1 else (today.year - 1, 12)
                        d = dt.date(y, mo, dn)
    except ValueError:
        return None
    if d > today or d < dt.date(2020, 1, 1):
        return None
    return d.isoformat()


def e11_src_text():
    if E11["src"] == "custom" and E11["end"]:
        return "কাস্টম তারিখ %s থেকে বিগত %s" % (E11["end"], e3_label(E11["months"]))
    if E11["src"] == "custom":
        return "কাস্টম তারিখ — তারিখ এখনও দাওনি (📅 বাটন চেপে লেখো)"
    return "ডাটাবেজের শেষ ক্যান্ডেল-দিন থেকে বিগত %s" % e3_label(E11["months"])


@with_market_text(E11, "e11")
def e11_text():
    ps = ", ".join(pairs.pretty(p) for p in E11["pairs"]) or "— (বাছাই করোনি)"
    st, cf = radar11.state(), radar11.cfg()
    on = "চালু ✅" if cf["on"] else "বন্ধ ⏸"
    if st["rules"]:
        when = dt.datetime.fromtimestamp(st["built_at"], pairs.BDT).strftime("%d %b %H:%M")
        w, l, u, o = radar11.tally(live.day_start(time.time()))
        radar_line = "📡 রাডার ১১: %s • তালিকায় %d স্লট (বানানো %s) • আজ ✅ %d ❌ %d" % (on, len(st["rules"]), when, w, l)
    else:
        radar_line = "📡 রাডার ১১: %s • তালিকা এখনও বানানো হয়নি" % on
    files = " + ".join(x for x, f in (("PDF", E11["pdf"]), ("CSV", E11["csv"])) if f) or "শুধু টেক্সট"
    mtg = " + ".join(E3_MTG[v] for v in sorted(E11["mtg"])) or "— (বাছাই করোনি)"
    lines = [
        "🎯 ইঞ্জিন ১১ — সিগন্যাল রাডার (ইঞ্জিন ১০ + ব্যাক-টেস্টের শেষ তারিখ বাছাই)", "",
        "ইঞ্জিন ১০-এর মতোই কাজ করে: ইঞ্জিন ৯-এর হিসাবে যে মিনিটে উইন ১০০%% (কমপক্ষে %d টা সিগন্যালসহ), সেগুলো রাডার তালিকায় যায়; "
        "লাইভে পরপর %d লস গেলে পরের ঘণ্টার স্লটের ৪৫ সেকেন্ড আগে UP/DOWN সিগন্যাল, তারপর WIN/LOSS।" % (E11["minsig"], E11["n"]), "",
        "⚙️ সেটিং:",
        "• টাইম ফ্রেম: %d মিনিট" % E11["tf"],
        "• সময়কাল (কত দিনের ব্যাক-টেস্ট): %s" % e3_label(E11["months"]),
        "• ব্যাক-টেস্ট শেষ হবে: %s" % e11_src_text(),
        "• MTG: %s" % mtg,
        "• ব্যাক-টু-ব্যাক লস: %d টা (%s)" % (E11["n"], E4_MODE[E11["mode"]]),
        "• ন্যূনতম সিগন্যাল: %d" % E11["minsig"],
        "• ফাইল (টেক্সটের সাথে): %s" % files,
        "• পেয়ার: %s" % ps, "",
        radar_line,
        "(তালিকা প্রতিদিন ১১:৩০-এর পর নিজে নতুন হয়, রাডার চালু থাকলে — কাস্টম তারিখ বাছা থাকলে ওই একই তারিখ ধরেই হয়)"]
    return "\n".join(lines)


@with_market("e11", E11)
def e11_kb():
    tick = e8_tick
    if E11["page"] == "pairs":
        rows, cur = [], []
        for p in pairs.plist(E11.get("mkt")):
            cur.append(Btn(tick(p in E11["pairs"], pairs.pretty(p)), callback_data="e11:tp:%s" % p))
            if len(cur) == 3:
                rows.append(cur)
                cur = []
        if cur:
            rows.append(cur)
        rows.append([Btn("সব পেয়ার", callback_data="e11:pall:0"), Btn("পরিষ্কার", callback_data="e11:pclr:0"), Btn("⬅️ ফিরে", callback_data="e11:pg:main")])
        return Markup(rows)
    on = radar11.cfg()["on"]
    custom = E11["src"] == "custom"
    return Markup([
        [Btn(tick(E11["tf"] == v, "%d মিনিট" % v), callback_data="e11:tf:%d" % v) for v in E11_TF_PRESETS]
        + [Btn(tick(E11["tf"] not in E11_TF_PRESETS, "✏️ %d মিনিট" % E11["tf"] if E11["tf"] not in E11_TF_PRESETS else "✏️"), callback_data="e11:tf:custom")],
        [Btn(tick(E11["months"] == v, "%dM" % v), callback_data="e11:mo:%d" % v) for v in E3_PRESETS]
        + [Btn(tick(E11["months"] not in E3_PRESETS, "✏️ " + e3_label(E11["months"]) if E11["months"] not in E3_PRESETS else "✏️"), callback_data="e11:mo:custom")],
        # NEW in engine 11: where the back-test period ends
        [Btn(tick(not custom, "🗄 ডাটাবেজের শেষ দিন থেকে"), callback_data="e11:src:db"),
         Btn(tick(custom, ("📅 কাস্টম: %s" % E11["end"]) if (custom and E11["end"]) else "📅 কাস্টম তারিখ থেকে"), callback_data="e11:src:custom")],
        [Btn(tick(v in E11["mtg"], lb), callback_data="e11:mtg:%d" % v) for v, lb in E3_MTG.items()],
        [Btn(tick(E11["n"] == v, "লস %d" % v), callback_data="e11:n:%d" % v) for v in range(1, 7)],
        # NEW: custom back-to-back loss count (✏️)
        [Btn(tick(E11["n"] > 6, "✏️ লস %d (কাস্টম)" % E11["n"] if E11["n"] > 6 else "✏️ লস কাস্টম"), callback_data="e11:n:custom")],
        [Btn(tick(E11["mode"] == v, lb), callback_data="e11:md:%s" % v) for v, lb in E4_MODE.items()],
        [Btn(tick(E11["minsig"] == v, "সি. ≥%d" % v), callback_data="e11:ms:%d" % v) for v in E11_MINSIG_PRESETS]
        + [Btn(tick(E11["minsig"] not in E11_MINSIG_PRESETS, "✏️ সি. ≥%d" % E11["minsig"] if E11["minsig"] not in E11_MINSIG_PRESETS else "✏️"), callback_data="e11:ms:custom")],
        [Btn(tick(E11["pdf"], "📄 PDF"), callback_data="e11:pdf:0"), Btn(tick(E11["csv"], "📊 CSV"), callback_data="e11:csv:0")],
        [Btn("💱 পেয়ার (%d)" % len(E11["pairs"]), callback_data="e11:pg:pairs")],
        [Btn("🔄 তালিকা বানাও", callback_data="e11:build:0"), Btn("📋 তালিকা দেখো", callback_data="e11:show:0")],
        [Btn("⏸ রাডার বন্ধ করো" if on else "📡 রাডার চালু করো", callback_data="e11:tg:0")]])


def e11_settings():
    return dict(tf=E11["tf"], months=E11["months"], months_label=e3_label(E11["months"]), mtg=sorted(E11["mtg"]), n=E11["n"],
                mode=E11["mode"], minsig=E11["minsig"], pdf=E11["pdf"], csv=E11["csv"], pairs=list(E11["pairs"]), mkt=E11.get("mkt", "real"),
                src=E11["src"], end=E11["end"] if E11["src"] == "custom" else None)


async def e11_build(chat_id, prog, st, auto=False):
    """Builds the radar-11 list (Neon is read here, once), saves it, sends the short text (+ PDF / CSV when chosen).
    prog is None for the daily automatic rebuild."""
    async def progress(i, n):
        if prog:
            try:
                await prog.edit_text("⏳ ইঞ্জিন ১১: %d/%d পেয়ার শেষ" % (i, n))
            except BadRequest:
                pass
    async with SCAN_LOCK:
        per = await radar11.build(st, progress)
    rules = [r for e in per if e for r in e["rules"]]
    otc = any(pairs.is_otc(p) for p in st["pairs"])
    if not otc:        # OTC has no live candles: its list is only shown/sent, the live radar list (real market) stays untouched
        meta = dict(st)
        meta["span"] = radar11.span_of(per)
        meta["short"] = radar11.short_notes(per, st)
        await radar11.set_rules(rules, meta)
    if prog:
        try:
            await prog.delete()
        except Exception:  # noqa
            pass
    texts = radar11.summary_text(per, st)
    if otc:
        texts[0] = "🧪 OTC মার্কেট (ডাটাবেজ থেকে, লাইভ রাডারে যায়নি)\n\n" + texts[0]
    if auto:
        texts[0] = "🔄 রাডার ১১ তালিকা আজকের জন্য নতুন হলো\n\n" + texts[0]
    for t in texts:
        await send(chat_id, t[:4000])
    stamp = dt.datetime.now(pairs.BDT).strftime("%Y%m%d_%H%M")
    try:
        if st.get("pdf"):
            bio = await asyncio.to_thread(radar11.radar_report11.make_pdf, per, st)
            bio.name = "engine11_radar_%s.pdf" % stamp
            await APP.bot.send_document(chat_id, bio, caption="সিগন্যাল রাডার ১১: সব ডিটেলস (PDF ইংরেজিতে)")
        if st.get("csv"):
            s_, g_ = await asyncio.to_thread(radar11.radar_report11.make_csv, per, st)
            await APP.bot.send_document(chat_id, io.BytesIO(s_), filename="engine11_slots_%s.csv" % stamp, caption="স্লট সারসংক্ষেপ (রাডারে আছে/নেই + কারণ)")
            await APP.bot.send_document(chat_id, io.BytesIO(g_), filename="engine11_signals_%s.csv" % stamp, caption="প্রতিটা সিগন্যালের তারিখ ও রেজাল্ট")
    except Exception:  # noqa
        log.exception("engine11 report files failed")
        await send(chat_id, "⚠️ তালিকা হয়েছে, কিন্তু PDF/CSV বানাতে সমস্যা হয়েছে।")


async def e11_refresh():
    """Daily automatic rebuild with the saved settings (called by radar11.refresh_loop)."""
    chat = radar11.cfg()["chat"]
    st = radar11.state()["meta"]
    if not chat or not st.get("pairs") or SCAN_LOCK.locked() or not source.enabled():
        return
    await e11_build(chat, None, st, auto=True)


async def cmd_engine11(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return await deny(update)
    only = [p for p in (pairs.norm(t) for a in (ctx.args or []) for t in a.replace(",", " ").split()) if p]
    if only:
        E11["pairs"] = list(dict.fromkeys(only))
        E11["mkt"] = "otc" if pairs.is_otc(only[0]) else "real"
    E11["page"] = "main"
    E3["wait"] = False
    E6["wait"] = False
    E8["wait"] = False
    E9["wait"] = False
    E10["wait"] = False
    E11["wait"] = False
    await update.effective_message.reply_text(style.fancy(e11_text()), reply_markup=e11_kb(), parse_mode="HTML")


def _e11_other_waits_off():
    E3["wait"] = False
    E6["wait"] = False
    E8["wait"] = False
    E9["wait"] = False
    E10["wait"] = False


async def on_e11_cb(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    if not allowed(update):
        return await q.answer("অনুমতি নেই", show_alert=True)
    parts = q.data.split(":")
    key, val = parts[1], parts[2]
    if key == "build":
        if not E11["pairs"]:
            return await q.answer("আগে অন্তত একটা পেয়ার বাছো", show_alert=True)
        _miss = data_missing(E11["pairs"])
        if _miss:
            return await q.answer(_miss, show_alert=True)
        if not E11["mtg"]:
            return await q.answer("অন্তত একটা MTG অপশন বাছো", show_alert=True)
        if E11["src"] == "custom" and not E11["end"]:
            return await q.answer("কাস্টম তারিখ বাছা আছে কিন্তু তারিখ লেখোনি। 📅 বাটন চেপে তারিখ লেখো, নয়তো 🗄 ডাটাবেজের শেষ দিন বাছো।", show_alert=True)
        if SCAN_LOCK.locked():
            return await q.answer("একটা স্ক্যান চলছে, শেষ হলে চাপো।", show_alert=True)
        await q.answer("শুরু হচ্ছে…")
        prog = await q.message.reply_text("⏳ ইঞ্জিন ১১: তালিকা বানানো শুরু…")

        async def run():
            try:
                await e11_build(q.message.chat_id, prog, e11_settings())
                if radar11.cfg()["on"]:
                    await radar11.set_cfg(chat=q.message.chat_id)
            except Exception as e:  # noqa
                log.exception("engine11 build failed")
                try:
                    await prog.edit_text("❌ ইঞ্জিন ১১ হয়নি: %s" % e)
                except Exception:  # noqa
                    pass
        ctx.application.bot_data["e11_job"] = asyncio.create_task(run())
        return
    if key == "show":
        await q.answer()
        for t in radar11.list_text():
            await q.message.reply_text(t[:4000])
        return
    if key == "tg":
        if not radar11.cfg()["on"] and not radar11.state()["rules"]:
            return await q.answer("আগে 🔄 তালিকা বানাও", show_alert=True)
        if not radar11.cfg()["on"] and not oanda.KEY:
            return await q.answer("OANDA key সেট করা নেই — লাইভ ক্যান্ডেল পাওয়া যাবে না", show_alert=True)
        await radar11.set_cfg(on=not radar11.cfg()["on"], chat=q.message.chat_id)
        await q.answer("রাডার ১১ চালু ✅" if radar11.cfg()["on"] else "রাডার ১১ বন্ধ ⏸")
    else:
        await q.answer()
    if key == "mk":
        E11["mkt"] = "otc" if val == "otc" else "real"
        E11["pairs"] = []
        E11["page"] = "main"
    elif key == "pg":
        E11["page"] = val
    elif key == "src" and val == "custom":
        E11["src"] = "custom"
        E11["wait"] = "date"
        _e11_other_waits_off()
        today = dt.datetime.now(pairs.BDT).date()
        await tidy.ask(q, E11, 
            "📅 কোন তারিখ থেকে বিগত %s ব্যাক-টেস্ট হবে লেখো (ওই তারিখটাও ধরা হবে):\n"
            "• শুধু দিন: 13 (এই মাসের ১৩ তারিখ; ভবিষ্যতের হলে আগের মাসের)\n"
            "• দিন/মাস: 13/11\n"
            "• পুরো তারিখ: 13-11-2026 অথবা 2026-11-13\n"
            "(আজ %s। আজকের বা ভবিষ্যতের অসম্পূর্ণ দিন ব্যাক-টেস্টে ধরা হয় না।)" % (
                e3_label(E11["months"]), today.isoformat()))
        try:
            await q.edit_message_text(style.fancy(e11_text()), reply_markup=e11_kb(), parse_mode="HTML")
        except BadRequest:
            pass
        return
    elif key == "src":
        E11["src"] = "db"
        E11["wait"] = False
    elif key in ("tf", "mo", "ms", "n") and val == "custom":
        E11["wait"] = {"tf": "tf", "mo": "months", "ms": "minsig", "n": "nloss"}[key]
        _e11_other_waits_off()
        ask = {"tf": "✏️ টাইম ফ্রেম কত মিনিট চাও লেখো (যেমন: 2, 3, 4, 5, 10, 15)।\nসংখ্যাটা ৬০-কে ভাগ করতে পারে এমন হতে হবে।",
               "mo": "✏️ কত দিনের ব্যাক-টেস্ট চাও লেখো:\n• মাস: 7 অথবা 7M\n• দিন: 45D\n• বছর: 1Y\n(সর্বোচ্চ %d দিন)" % E3_MAX_DAYS,
               "ms": "✏️ রাডারে ঢুকতে একটা মিনিটে কমপক্ষে কয়টা সিগন্যাল লাগবে লেখো (১ থেকে ৫০)।",
               "n": "✏️ পরপর (ব্যাক-টু-ব্যাক) কয়টা লস হলে সিগন্যাল নিতে চাও লেখো (১ থেকে ২০)।\nযেমন: 7"}[key]
        await tidy.ask(q, E11, ask)
        return
    elif key == "tf":
        E11["wait"] = False
        E11["tf"] = int(val)
    elif key == "mo":
        E11["wait"] = False
        E11["months"] = int(val)
    elif key == "ms":
        E11["wait"] = False
        E11["minsig"] = int(val)
    elif key in ("pdf", "csv"):
        E11[key] = not E11[key]
    elif key == "mtg":
        v = int(val)
        E11["mtg"] = [x for x in E11["mtg"] if x != v] if v in E11["mtg"] else sorted(E11["mtg"] + [v])
    elif key == "n":
        E11["wait"] = False
        E11["n"] = int(val)
    elif key == "md":
        E11["mode"] = val
    elif key == "tp":
        E11["pairs"] = [p for p in E11["pairs"] if p != val] if val in E11["pairs"] else E11["pairs"] + [val]
    elif key == "pall":
        E11["pairs"] = list(pairs.plist(E11.get("mkt")))
    elif key == "pclr":
        E11["pairs"] = []
    try:
        await q.edit_message_text(style.fancy(e11_text()), reply_markup=e11_kb(), parse_mode="HTML")
    except BadRequest:
        pass


async def on_e11_text(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    """Reply to a ✏️ / 📅 prompt of /engine11 (called from on_e3_text): custom date, period, time frame, loss count or minimum signals."""
    txt = (update.effective_message.text or "").strip().translate(str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789"))
    w = E11["wait"]
    if w == "date":
        d = e11_parse_date(txt)
        if d is None:
            return await tidy.err(update.effective_message, E11, "বুঝিনি। এভাবে লেখো: 13 / 13/11 / 13-11-2026 / 2026-11-13 (আজকের তারিখ বা তার আগের তারিখ হতে হবে)")
        E11["end"] = d
        E11["src"] = "custom"
    elif w == "tf":
        t = txt.lower().replace("মিনিট", "").replace("min", "").replace("m", "").strip()
        if not t.isdigit() or not (1 <= int(t) <= 30) or 60 % int(t):
            return await tidy.err(update.effective_message, E11, "বুঝিনি। এমন একটা সংখ্যা লেখো যেটা ৬০-কে ভাগ করে: 1, 2, 3, 4, 5, 6, 10, 12, 15, 20, 30")
        E11["tf"] = int(t)
    elif w == "minsig":
        if not txt.isdigit() or not (1 <= int(txt) <= 50):
            return await tidy.err(update.effective_message, E11, "বুঝিনি। ১ থেকে ৫০-এর মধ্যে একটা সংখ্যা লেখো।")
        E11["minsig"] = int(txt)
    elif w == "nloss":
        t = txt.lower().replace("লস", "").replace("loss", "").strip()
        if not t.isdigit() or not (1 <= int(t) <= 20):
            return await tidy.err(update.effective_message, E11, "বুঝিনি। ১ থেকে ২০-এর মধ্যে একটা সংখ্যা লেখো (যেমন: 7)।")
        E11["n"] = int(t)
    else:
        months = e3_parse_period(txt)
        if months is None:
            return await tidy.err(update.effective_message, E11, "বুঝিনি। এভাবে লেখো: 7 / 7M / 45D / 1Y (১–%d দিনের মধ্যে)" % E3_MAX_DAYS)
        E11["months"] = months
    E11["wait"] = False
    E11["page"] = "main"
    await tidy.finish(update.effective_message, E11, style.fancy(e11_text()), e11_kb(), "HTML")


# ---------------------------------------------------------------- /engine4  (Loss-streak signal finder)
E4 = dict(mkt="real", tf=5, mtg=1, n=2, scope="day", mode="exact", side="G", months=1, out="PDF", pairs=[], minutes=[], page="main")
E4_SIDE = {"G": "🟢 গ্রিন", "R": "🔴 রেড", "GR": "দুটোই"}
E4_SCOPE = {"day": "ডে", "chain": "চেইন"}
E4_MODE = {"exact": "ঠিক N", "atleast": "N বা বেশি"}
E4_OUT = {"PDF": "PDF", "CSV": "CSV", "BOTH": "দুটোই"}


@with_market_text(E4, "e4")
def e4_text():
    ps = ", ".join(pairs.pretty(p) for p in E4["pairs"]) or "— (বাছাই করোনি)"
    ms = " ".join(":%02d" % m for m in sorted(E4["minutes"])) or "— (বাছাই করোনি)"
    return ("🎯 ইঞ্জিন ৪ — ব্যাক-টু-ব্যাক লসের পর সিগন্যাল\n\n"
            "প্রতি ঘণ্টার (@@HRS@@, UTC+6) বাছাই করা মিনিটে তুমি গ্রিন/রেড ট্রেড করলে — পরপর N টা লস হওয়ার পর পরের ট্রেডটা "
            "নির্বাচিত সময়ের মধ্যে কয়বার এসেছে, কয়টা উইন, কয়টা লস, কয়টা ডোজি — সেটা বের করে।\n\n"
            "⚙️ এখনকার সেটিং:\n• টাইম ফ্রেম: %d মিনিট\n• MTG: %s\n• ব্যাক-টু-ব্যাক লস: %d টা (%s)\n• গণনা: %s\n• ডিরেকশন: %s\n• সময়কাল: %s\n• আউটপুট: %s\n• পেয়ার: %s\n• মিনিট: %s\n• ডোজি: উইন হিসেবে গোনা হয়\n\n"
            "ℹ️ ঠিক N বনাম N বা বেশি (N = পরপর লসের সংখ্যা):\n"
            "• ঠিক N: পরপর ঠিক N টা লস হওয়ার পর পরের ট্রেডটাই শুধু সিগন্যাল। (N=২, লস-লস-উইন → ৩য় ট্রেড সিগন্যাল। লস-লস-লস-লস হলে ৩য় ট্রেড সিগন্যাল, ৪র্থটা সিগন্যাল না)\n"
            "• N বা বেশি: N বা তার বেশি লস চলতে থাকলে প্রতিটা পরের ট্রেড সিগন্যাল। (N=২, লস-লস-লস-লস → ৩য় ও ৪র্থ দুটোই সিগন্যাল)\n\n"
            "বাছাই করে ▶️ চালাও চাপো। (/engine4 USDJPY লিখলে পেয়ার আগে থেকেই বাছা হবে)" % (
                E4["tf"], engine4.engine3.MODES[E4["mtg"]].replace("No-MTG", "নন-MTG"), E4["n"], E4_MODE[E4["mode"]], E4_SCOPE[E4["scope"]],
                E4_SIDE[E4["side"]], E3_MONTHS[E4["months"]], E4_OUT[E4["out"]], ps, ms))


@with_market("e4", E4)
def e4_kb():
    def tick(on, label):
        return ("✅ " if on else "") + label
    if E4["page"] == "pairs":
        rows, cur = [], []
        for p in pairs.plist(E4.get("mkt")):
            cur.append(Btn(tick(p in E4["pairs"], pairs.pretty(p)), callback_data="e4:tp:%s" % p))
            if len(cur) == 3:
                rows.append(cur)
                cur = []
        if cur:
            rows.append(cur)
        rows.append([Btn("সব পেয়ার", callback_data="e4:pall:0"), Btn("পরিষ্কার", callback_data="e4:pclr:0"), Btn("⬅️ ফিরে", callback_data="e4:pg:main")])
        return Markup(rows)
    if E4["page"] == "minutes":
        rows, cur = [], []
        for m in range(0, 60, E4["tf"]):
            cur.append(Btn(tick(m in E4["minutes"], "%02d" % m), callback_data="e4:tm:%d" % m))
            if len(cur) == 6:
                rows.append(cur)
                cur = []
        if cur:
            rows.append(cur)
        rows.append([Btn("সব মিনিট", callback_data="e4:mall:0"), Btn("পরিষ্কার", callback_data="e4:mclr:0"), Btn("⬅️ ফিরে", callback_data="e4:pg:main")])
        return Markup(rows)
    return Markup([
        [Btn(tick(E4["tf"] == v, "%d মিনিট" % v), callback_data="e4:tf:%d" % v) for v in (1, 3, 5)],
        [Btn(tick(E4["mtg"] == v, lb), callback_data="e4:mtg:%d" % v) for v, lb in enumerate(["নন-MTG", "MTG1", "MTG2", "MTG3"])],
        [Btn(tick(E4["n"] == v, "লস %d" % v), callback_data="e4:n:%d" % v) for v in range(1, 7)],
        [Btn(tick(E4["scope"] == v, lb), callback_data="e4:sc:%s" % v) for v, lb in E4_SCOPE.items()]
        + [Btn(tick(E4["mode"] == v, lb), callback_data="e4:md:%s" % v) for v, lb in E4_MODE.items()],
        [Btn(tick(E4["side"] == v, lb), callback_data="e4:sd:%s" % v) for v, lb in E4_SIDE.items()],
        [Btn(tick(E4["months"] == v, lb), callback_data="e4:mo:%d" % v) for v, lb in E3_MONTHS.items()],
        [Btn(tick(E4["out"] == v, lb), callback_data="e4:out:%s" % v) for v, lb in E4_OUT.items()],
        [Btn("💱 পেয়ার (%d)" % len(E4["pairs"]), callback_data="e4:pg:pairs"), Btn("⏱ মিনিট (%d)" % len(E4["minutes"]), callback_data="e4:pg:minutes")],
        [Btn("▶️ চালাও", callback_data="e4:run:0")]])


async def e4_job(chat_id, prog, st):
    async def progress(t):
        try:
            await prog.edit_text(t)
        except BadRequest:
            pass
    _miss = data_missing(st["pairs"])
    if _miss:
        return await progress("❌ " + _miss)
    days = engine4.engine3.PERIOD_DAYS[st["months"]]
    stamp = dt.datetime.now(pairs.BDT).strftime("%Y%m%d_%H%M")
    sides = ["G", "R"] if st["side"] == "GR" else [st["side"]]
    missing = []
    try:
        async with SCAN_LOCK:       # same lock as /scan, /engine2, /engine3 (Render's small RAM)
            for i, pair in enumerate(st["pairs"]):
                await progress("⏳ ইঞ্জিন ৪: %d/%d • %s" % (i + 1, len(st["pairs"]), pairs.pretty(pair)))
                now = int(time.time())
                ts, o, c = await asyncio.to_thread(source.load_oc, pair, now - (days + 10) * 86400, now + 86400)
                res = await asyncio.to_thread(engine4.analyze, pair, ts, o, c, st["tf"], st["months"], st["minutes"], sides,
                                              st["mtg"], st["n"], st["scope"], st["mode"] == "atleast")
                if res is None:
                    missing.append(pairs.pretty(pair))
                    continue
                head = "🎯 %s • %d মিনিট • %s • পরপর %d লস (%s, %s) • %s • %d ট্রেডিং-দিন (%s → %s)" % (
                    pairs.pretty(pair), st["tf"], engine4.engine3.MODES[st["mtg"]].replace("No-MTG", "নন-MTG"), st["n"], E4_MODE[st["mode"]],
                    E4_SCOPE[st["scope"]], E3_MONTHS[st["months"]], len(res["days"]),
                    engine4.engine3.day_date(res["d0"], res["days"][0]), engine4.engine3.day_date(res["d0"], res["days"][-1]))
                tag = "%s_M%d_%s" % (pair, st["tf"], stamp)
                if st["out"] in ("PDF", "BOTH"):
                    await progress("⏳ PDF বানাচ্ছি: %s" % pairs.pretty(pair))
                    bio = await asyncio.to_thread(engine4.make_pdf, res)
                    bio.name = "engine4_%s.pdf" % tag
                    note = "" if res.get("pdf_lang") == "bn" else "\n(বাংলা ফন্ট/শেপিং সার্ভারে নেই, তাই PDF ইংরেজিতে)"
                    await APP.bot.send_document(chat_id, bio, caption=(head[:900] + note))
                if st["out"] in ("CSV", "BOTH"):
                    s_, g_ = await asyncio.to_thread(engine4.make_csv, res)
                    await APP.bot.send_document(chat_id, io.BytesIO(s_), filename="engine4_summary_%s.csv" % tag, caption="সিগন্যাল/উইন/লস সারসংক্ষেপ")
                    await APP.bot.send_document(chat_id, io.BytesIO(g_), filename="engine4_signals_%s.csv" % tag, caption="প্রতিটা সিগন্যালের তারিখ, ঘণ্টা ও ফলাফল")
    except Exception as e:  # noqa
        log.exception("engine4 failed")
        return await progress("❌ ইঞ্জিন ৪ হয়নি: %s" % e)
    try:
        await prog.delete()
    except Exception:  # noqa
        pass
    if missing:
        await send(chat_id, "ডেটা নেই/কম: %s" % ", ".join(missing))
    await send(chat_id, "✅ ইঞ্জিন ৪ শেষ।")


async def cmd_engine4(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return await deny(update)
    only = [p for p in (pairs.norm(t) for a in (ctx.args or []) for t in a.replace(",", " ").split()) if p]
    if only:
        E4["pairs"] = list(dict.fromkeys(only))
        E4["mkt"] = "otc" if pairs.is_otc(only[0]) else "real"
    E4["page"] = "main"
    await update.effective_message.reply_text(style.fancy(e4_text()), reply_markup=e4_kb(), parse_mode="HTML")


async def on_e4_cb(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    if not allowed(update):
        return await q.answer("অনুমতি নেই", show_alert=True)
    _, key, val = q.data.split(":", 2)
    if key == "run":
        if not E4["pairs"] or not E4["minutes"]:
            return await q.answer("আগে অন্তত একটা পেয়ার আর একটা মিনিট বাছো", show_alert=True)
        if SCAN_LOCK.locked():
            return await q.answer("একটা স্ক্যান চলছে, শেষ হলে চাপো।", show_alert=True)
        await q.answer("শুরু হচ্ছে…")
        prog = await q.message.reply_text("⏳ ইঞ্জিন ৪ শুরু…")
        st = dict(E4, pairs=list(E4["pairs"]), minutes=sorted(E4["minutes"]))
        ctx.application.bot_data["e4_job"] = asyncio.create_task(e4_job(q.message.chat_id, prog, st))
        return
    await q.answer()
    if key == "mk":
        E4["mkt"] = "otc" if val == "otc" else "real"
        E4["pairs"] = []
        E4["page"] = "main"
    elif key == "pg":
        E4["page"] = val
    elif key == "tf":
        E4["tf"] = int(val)
        E4["minutes"] = [m for m in E4["minutes"] if m % E4["tf"] == 0]
    elif key == "mtg":
        E4["mtg"] = int(val)
    elif key == "n":
        E4["n"] = int(val)
    elif key == "sc":
        E4["scope"] = val
    elif key == "md":
        E4["mode"] = val
    elif key == "sd":
        E4["side"] = val
    elif key == "mo":
        E4["months"] = int(val)
    elif key == "out":
        E4["out"] = val
    elif key == "tp":
        E4["pairs"] = [p for p in E4["pairs"] if p != val] if val in E4["pairs"] else E4["pairs"] + [val]
    elif key == "pall":
        E4["pairs"] = list(pairs.plist(E4.get("mkt")))
    elif key == "pclr":
        E4["pairs"] = []
    elif key == "tm":
        m = int(val)
        E4["minutes"] = [x for x in E4["minutes"] if x != m] if m in E4["minutes"] else E4["minutes"] + [m]
    elif key == "mall":
        E4["minutes"] = list(range(0, 60, E4["tf"]))
    elif key == "mclr":
        E4["minutes"] = []
    try:
        await q.edit_message_text(style.fancy(e4_text()), reply_markup=e4_kb(), parse_mode="HTML")
    except BadRequest:
        pass


# ---------------------------------------------------------------- /stop  (stops every running scan / engine job)
STOP_NAMES = {"scan_job": "/scan", "e2_job": "ইঞ্জিন ২", "e3_job": "ইঞ্জিন ৩", "e4_job": "ইঞ্জিন ৪", "e6_job": "ইঞ্জিন ৬", "e8_job": "ইঞ্জিন ৮",
              "e9_job": "ইঞ্জিন ৯", "e10_job": "ইঞ্জিন ১০", "e11_job": "ইঞ্জিন ১১", "engine12_job": "ইঞ্জিন ১২", "engine13_job": "ইঞ্জিন ১৩",
              "engine14_job": "ইঞ্জিন ১৪", "engine15_job": "ইঞ্জিন ১৫", "engine16_job": "ইঞ্জিন ১৬", "engine17_job": "ইঞ্জিন ১৭", "engine18_job": "ইঞ্জিন ১৮", "engine19_job": "ইঞ্জিন ১৯", "auto_scan_task": "অটো স্ক্যান (নিজে থেকে চলা)",
              "radar_refresh_task": "ইঞ্জিন ১০ রেডার তালিকার অটো রিফ্রেশ", "radar11_refresh_task": "ইঞ্জিন ১১ রেডার তালিকার অটো রিফ্রেশ", "radar17_refresh_task": "ইঞ্জিন ১৭ রেডার তালিকার অটো রিফ্রেশ"}


def _stop_all(bd, lock, me=None):
    """Cancels every running job task (bot_data keys ending with _job) and whoever holds the scan lock. -> list of names stopped.
    Live alert / result loops are NOT touched (they are not scans)."""
    stopped, seen = [], set()
    for key in list(bd):
        t = bd[key]
        if key.endswith("_job") and isinstance(t, asyncio.Task) and not t.done() and t is not me:
            t.cancel()
            seen.add(t)
            stopped.append(STOP_NAMES.get(key, key))
    h = getattr(lock, "holder", None)
    if h is not None and not h.done() and h is not me and h not in seen:
        name = next((STOP_NAMES.get(k, k) for k, v in bd.items() if v is h), None)
        if name is None:
            try:
                name = "অন্য একটা কাজ (%s)" % h.get_coro().__qualname__
            except Exception:  # noqa
                name = "অন্য একটা কাজ"
        h.cancel()
        stopped.append(name)
    return stopped


async def cmd_stop(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return await deny(update)
    msg = update.effective_message
    stopped = _stop_all(ctx.application.bot_data, SCAN_LOCK, asyncio.current_task())
    for m in (engine12, engine13, engine14, engine15, engine16, engine17, engine18, engine19, bugotc, mtgshift, trendfilter):      # also forget any pending ✏️ prompt
        cw = getattr(m, "_clear_wait", None) if m is not None else None
        if cw:
            try:
                await cw(update, ctx)
            except Exception:  # noqa
                pass
    await asyncio.sleep(0.5)        # let the cancelled jobs release the lock
    if not stopped:
        return await msg.reply_text("⏹ কিছুই চলছিল না।" + ("" if not SCAN_LOCK.locked() else "\n⚠️ তবু লক ধরা আছে, ১০ সেকেন্ড পর আবার /stop দাও।"))
    txt = "⏹ থামিয়েছি:\n" + "\n".join("• " + n for n in stopped)
    if any("অটো" in n for n in stopped):
        txt += "\n\nℹ️ অটো কাজটা বন্ধ হয়ে গেল, সার্ভার রিস্টার্ট/ডিপ্লয় হলে আবার নিজে চালু হবে।"
    txt += "\n\nডাটাবেজ থেকে যেটা এই মুহূর্তে লোড হচ্ছিল সেটা কয়েক সেকেন্ডে নিজে শেষ হবে, কিন্তু কোনো রেজাল্ট আর আসবে না।"
    if SCAN_LOCK.locked():
        txt += "\n⚠️ লক এখনো ধরা, ১০ সেকেন্ড পর আবার /stop দাও।"
    await msg.reply_text(txt)


# ---------------------------------------------------------------- /others  (hidden commands as buttons)
# Commands listed here are NOT in the "/" menu or the /start list any more; /others shows them as buttons.
# The typed commands (/live, /engine3 ...) still work. To move one more command here: add a line below, then remove its
# BotCommand from post_init and its line from _head_cmds_all.
def _others_items():
    items = [("stop", "⏹ স্টপ (সব বন্ধ)", cmd_stop), ("live", "🔔 লাইভ অ্যালার্ট", cmd_live), ("status", "📊 স্ট্যাটাস", cmd_status), ("data", "🗂 ডেটা কভারেজ", cmd_data),
             ("check", "🔍 স্লট চেক", cmd_check)]
    if engine3 is not None:
        items.append(("engine3", "ইঞ্জিন ৩", cmd_engine3))
    if engine4 is not None:
        items.append(("engine4", "ইঞ্জিন ৪", cmd_engine4))
    if engine9 is not None:
        items.append(("engine9", "ইঞ্জিন ৯", cmd_engine9))
    if radar is not None:
        items.append(("engine10", "ইঞ্জিন ১০", cmd_engine10))
    if radar11 is not None:
        items.append(("engine11", "ইঞ্জিন ১১", cmd_engine11))
    if engine12 is not None:
        items.append(("engine12", "ইঞ্জিন ১২", engine12.cmd_engine12))
    if engine13 is not None:
        items.append(("engine13", "ইঞ্জিন ১৩", engine13.cmd_engine13))
    return items


async def cmd_others(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not allowed(update):
        return await deny(update)
    btns = [Btn(lb, callback_data="oth:" + name) for name, lb, _fn in _others_items()]
    rows = [btns[i:i + 2] for i in range(0, len(btns), 2)]
    await update.effective_message.reply_text("📂 অন্যান্য — যেটা চালাতে চাও চাপো:", reply_markup=Markup(rows))


async def on_others_cb(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    if not allowed(update):
        return await q.answer("অনুমতি নেই", show_alert=True)
    await q.answer()
    fn = {n: f for n, _lb, f in _others_items()}.get(q.data.split(":", 1)[1])
    if fn is None:
        return
    for m in (engine12, engine13, engine14, engine15, engine16, engine17, engine18, engine19, bugotc, mtgshift, trendfilter):      # same as typing a command: forget a pending ✏️ prompt
        cw = getattr(m, "_clear_wait", None) if m is not None else None
        if cw:
            await cw(update, ctx)
    await fn(update, ctx)       # ctx.args is empty (so /check shows its usage text)


# ---------------------------------------------------------------- background
async def auto_scan_loop(app):
    """Neon is read only when a scan is due (the next due time is kept in memory), so it can sleep in between."""
    await asyncio.sleep(90)
    due = 0.0
    try:
        if rdb.enabled():
            run = await asyncio.to_thread(rdb.latest_run)
            due = (run[2] if run else 0) + AUTO_SCAN_HOURS * 3600
    except Exception:  # noqa
        log.exception("auto scan: first check")
    while True:
        try:
            if source.enabled() and rdb.enabled() and not SCAN_LOCK.locked() and time.time() >= due:
                async def quiet(_t):
                    return None
                _, txt, new_txt = await do_scan(quiet)
                due = time.time() + AUTO_SCAN_HOURS * 3600
                for uid in ALLOWED:
                    await send(uid, "🔄 অটো স্ক্যান\n" + txt[:3500])
                    if new_txt:
                        await send(uid, new_txt[:3900])
        except Exception:  # noqa
            log.exception("auto scan")
            due = time.time() + 3600  # try again in an hour
        await asyncio.sleep(600)


async def post_init(app):
    global APP
    APP = app
    _eng_cmds = [
        (engine6, BotCommand("engine6", "ইঞ্জিন ৬: গ্রিন/রেড র‍্যাংকড চার্ট (একদিনের কম B2B লস আগে)")),
        (engine8, BotCommand("engine8", "ইঞ্জিন ৮: সর্বনিম্ন B2B লসের মিনিট টেক্সটে (গ্রিন/রেড)")),
    ]
    cmds = [BotCommand("others", "অন্যান্য: লাইভ, স্ট্যাটাস, ডেটা, চেক, ইঞ্জিন ৩/৪/৯/১০/১১/১২/১৩ বাটনে")] + [c for m, c in _eng_cmds if m is not None] + [BotCommand("db", "ডাটাবেজ: সাইজ, কত দিনের ডেটা (রিয়েল + OTC)"),
            BotCommand("id", "আমার Telegram ID"), BotCommand("stop", "⏹ স্টপ: চলতে থাকা সব স্ক্যান/ইঞ্জিন থামাও")]
    if otctest is not None:
        cmds += [otctest.COMMAND, otctest.COMMAND_REAL]
    if engine14 is not None:
        cmds.append(engine14.COMMAND)
    if engine15 is not None:
        cmds.append(engine15.COMMAND)
    if engine16 is not None:
        cmds.append(engine16.COMMAND)
    if engine17 is not None:
        cmds.append(engine17.COMMAND)
    if engine18 is not None:
        cmds.append(engine18.COMMAND)
    if engine19 is not None:
        cmds.append(engine19.COMMAND)
    if bugotc is not None:
        cmds.append(bugotc.COMMAND)
    if mtgshift is not None:
        cmds.append(mtgshift.COMMAND)
    if trendfilter is not None:
        cmds.append(trendfilter.COMMAND)
    try:
        await app.bot.set_my_commands(cmds)
    except Exception:  # noqa
        log.exception("set_my_commands")
    if rdb.enabled():
        try:
            await asyncio.to_thread(rdb.init)
            await live.load_state()
            if radar is not None:
                await radar.load_state()
            if radar11 is not None:
                await radar11.load_state()
        except Exception:  # noqa
            log.exception("results database init failed")
    else:
        log.error("RESULTS_DATABASE_URL missing")
    if not source.enabled():
        log.error("DATABASE_URL_* missing")
    app.bot_data["alert_task"] = asyncio.create_task(live.alert_loop(send))
    app.bot_data["result_task"] = asyncio.create_task(live.result_loop(send))
    if AUTO_SCAN:
        app.bot_data["auto_scan_task"] = asyncio.create_task(auto_scan_loop(app))
    else:
        log.info("auto scan is OFF (set AUTO_SCAN=on to enable)")
    if radar is not None:
        app.bot_data["radar_alert_task"] = asyncio.create_task(radar.alert_loop(send))
        app.bot_data["radar_result_task"] = asyncio.create_task(radar.result_loop(send))
        app.bot_data["radar_refresh_task"] = asyncio.create_task(radar.refresh_loop(e10_refresh))
    if radar11 is not None:
        app.bot_data["radar11_alert_task"] = asyncio.create_task(radar11.alert_loop(send))
        app.bot_data["radar11_result_task"] = asyncio.create_task(radar11.result_loop(send))
        app.bot_data["radar11_refresh_task"] = asyncio.create_task(radar11.refresh_loop(e11_refresh))
    if engine17 is not None:
        try:
            await engine17.start_tasks(app, send)       # loads the saved radar-17 list + starts its alert / result / refresh loops
        except Exception:  # noqa
            log.exception("engine17 start failed")


class Health(BaseHTTPRequestHandler):
    def _r(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.end_headers()

    def do_GET(self):
        self._r()
        self.wfile.write(b"ok")

    def do_HEAD(self):
        self._r()

    def log_message(self, *a):
        pass


class Quiet(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        pass


def serve():
    Quiet(("0.0.0.0", int(os.environ.get("PORT", "10000"))), Health).serve_forever()


def main():
    threading.Thread(target=serve, daemon=True).start()
    app = Application.builder().token(BOT_TOKEN).post_init(post_init).build()
    app.add_error_handler(on_error)
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("live", cmd_live))
    app.add_handler(CommandHandler("status", cmd_status))
    app.add_handler(CommandHandler("data", cmd_data))
    app.add_handler(CommandHandler("db", cmd_db))
    app.add_handler(CommandHandler("check", cmd_check))
    if engine3 is not None:
        app.add_handler(CommandHandler("engine3", cmd_engine3))
    if engine4 is not None:
        app.add_handler(CommandHandler("engine4", cmd_engine4))
    if engine6 is not None:
        app.add_handler(CommandHandler("engine6", cmd_engine6))
    if engine8 is not None:
        app.add_handler(CommandHandler("engine8", cmd_engine8))
    if engine9 is not None:
        app.add_handler(CommandHandler("engine9", cmd_engine9))
    if radar is not None:
        app.add_handler(CommandHandler("engine10", cmd_engine10))
    if radar11 is not None:
        app.add_handler(CommandHandler("engine11", cmd_engine11))
    app.add_handler(CommandHandler("id", cmd_id))
    app.add_handler(CommandHandler("stop", cmd_stop, block=False))
    app.add_handler(CommandHandler("others", cmd_others))
    app.add_handler(CallbackQueryHandler(on_others_cb, pattern=r"^oth:"))
    app.add_handler(CallbackQueryHandler(on_live_cb, pattern=r"^lv:"))
    if engine3 is not None:
        app.add_handler(CallbackQueryHandler(on_e3_cb, pattern=r"^e3:"))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_e3_text))
    if engine4 is not None:
        app.add_handler(CallbackQueryHandler(on_e4_cb, pattern=r"^e4:"))
    if engine6 is not None:
        app.add_handler(CallbackQueryHandler(on_e6_cb, pattern=r"^e6:"))
    if engine8 is not None:
        app.add_handler(CallbackQueryHandler(on_e8_cb, pattern=r"^e8:"))
    if engine9 is not None:
        app.add_handler(CallbackQueryHandler(on_e9_cb, pattern=r"^e9:"))
    if radar is not None:
        app.add_handler(CallbackQueryHandler(on_e10_cb, pattern=r"^e10:"))
    if radar11 is not None:
        app.add_handler(CallbackQueryHandler(on_e11_cb, pattern=r"^e11:"))
    if otctest is not None:
        otctest.register(app, send, allowed, deny, SCAN_LOCK, lambda: APP.bot)       # /otctest (own command, own handlers)
    if engine12 is not None:
        engine12.register(app, send, allowed, deny, SCAN_LOCK, lambda: APP.bot)      # /engine12 (own command, own handlers)
    if engine13 is not None:
        engine13.register(app, send, allowed, deny, SCAN_LOCK, lambda: APP.bot)      # /engine13 (own command, own handlers)
    if engine14 is not None:
        engine14.register(app, send, allowed, deny, SCAN_LOCK, lambda: APP.bot)      # /engine14 (own command, own handlers)
    if engine15 is not None:
        engine15.register(app, send, allowed, deny, SCAN_LOCK, lambda: APP.bot)      # /engine15 (own command, own handlers)
    if engine16 is not None:
        engine16.register(app, send, allowed, deny, SCAN_LOCK, lambda: APP.bot)      # /engine16 (own command, own handlers)

        async def _forget_prompts_for16(update, ctx):      # using /engine16 forgets a pending ✏️ prompt of the other engines
            for m in (engine12, engine13, engine14, engine15, bugotc, mtgshift):
                cw = getattr(m, "_clear_wait", None) if m is not None else None
                if cw:
                    await cw(update, ctx)

        app.add_handler(CommandHandler("engine16", _forget_prompts_for16), group=-16)
        app.add_handler(CallbackQueryHandler(_forget_prompts_for16, pattern=r"^e16:"), group=-16)
    if engine17 is not None:
        engine17.register(app, send, allowed, deny, SCAN_LOCK, lambda: APP.bot)      # /engine17 (own command, own handlers)

        async def _forget_prompts_for17(update, ctx):      # using /engine17 forgets a pending ✏️ prompt of the other engines
            for m in (engine12, engine13, engine14, engine15, engine16, engine18, engine19, bugotc, mtgshift):
                cw = getattr(m, "_clear_wait", None) if m is not None else None
                if cw:
                    await cw(update, ctx)

        app.add_handler(CommandHandler("engine17", _forget_prompts_for17), group=-19)
        app.add_handler(CallbackQueryHandler(_forget_prompts_for17, pattern=r"^e17:"), group=-19)
    if engine18 is not None:
        engine18.register(app, send, allowed, deny, SCAN_LOCK, lambda: APP.bot)      # /engine18 (own command, own handlers)

        async def _forget_prompts_for18(update, ctx):      # using /engine18 forgets a pending ✏️ prompt of the other engines
            for m in (engine12, engine13, engine14, engine15, engine16, engine17, engine19, bugotc, mtgshift):
                cw = getattr(m, "_clear_wait", None) if m is not None else None
                if cw:
                    await cw(update, ctx)

        app.add_handler(CommandHandler("engine18", _forget_prompts_for18), group=-22)
        app.add_handler(CallbackQueryHandler(_forget_prompts_for18, pattern=r"^e18:"), group=-22)
    if engine19 is not None:
        engine19.register(app, send, allowed, deny, SCAN_LOCK, lambda: APP.bot)      # /engine19 (own command, own handlers)

        async def _forget_prompts_for19(update, ctx):      # using /engine19 forgets a pending ✏️ prompt of the other engines
            for m in (engine12, engine13, engine14, engine15, engine16, engine17, engine18, bugotc, mtgshift, trendfilter):
                cw = getattr(m, "_clear_wait", None) if m is not None else None
                if cw:
                    await cw(update, ctx)

        app.add_handler(CommandHandler("engine19", _forget_prompts_for19), group=-27)
        app.add_handler(CallbackQueryHandler(_forget_prompts_for19, pattern=r"^e19:"), group=-27)
    if bugotc is not None:
        bugotc.register(app, send, allowed, deny, SCAN_LOCK, lambda: APP.bot)        # /bugotcchecker (own command, own handlers)
    if mtgshift is not None:
        mtgshift.register(app, send, allowed, deny, SCAN_LOCK, lambda: APP.bot)      # /mtgshift (own command, own handlers)
    if trendfilter is not None:
        trendfilter.register(app, send, allowed, deny, SCAN_LOCK, lambda: APP.bot)   # /trendfilter (own command, own handlers)

        async def _forget_prompts_fortf(update, ctx):      # using /trendfilter forgets a pending ✏️ prompt / armed list of the other engines
            for m in (engine12, engine13, engine14, engine15, engine16, engine17, engine18, engine19, bugotc, mtgshift):
                cw = getattr(m, "_clear_wait", None) if m is not None else None
                if cw:
                    await cw(update, ctx)

        app.add_handler(CommandHandler("trendfilter", _forget_prompts_fortf), group=-24)
        app.add_handler(CallbackQueryHandler(_forget_prompts_fortf, pattern=r"^tf:"), group=-24)
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
