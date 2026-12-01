"""tidy.py — chat-clean helper for every "✏️ লেখো" prompt.

Before: dashboard -> press ✏️ -> bot sends a prompt message -> you type -> bot sends a NEW dashboard.
        (3 extra messages every time, the old dashboard stays far up in the chat)

Now:    dashboard -> press ✏️ -> bot sends a prompt message -> you type -> the prompt and your typed message are
        DELETED and the SAME dashboard (the one you pressed) is edited in place with the new value.

Nothing about any engine's logic / settings / results is touched; this module only decides what happens to the
messages around a prompt. If anything fails (message too old, already deleted, no delete permission ...) it falls
back to the old behaviour (a new dashboard message), so the flow never breaks.
"""
import logging

from telegram.error import BadRequest, TelegramError

log = logging.getLogger("tidy")

# id(state dict) -> {"chat": chat_id, "dash": dashboard message id, "junk": [message ids to delete at the end]}
_T = {}


async def _del(bot, chat_id, mid):
    try:
        await bot.delete_message(chat_id, mid)
    except TelegramError as e:           # already deleted / too old / no right — never fatal
        log.debug("delete %s failed: %s", mid, e)


async def drop(bot, state):
    """Delete a leftover prompt (and anything attached to it) of this state, if there is one."""
    t = _T.pop(id(state), None)
    if t:
        for mid in t["junk"]:
            await _del(bot, t["chat"], mid)


async def ask(q, state, text, **kw):
    """Send the ✏️ prompt under the dashboard `q.message` and remember both, so finish() can tidy up later."""
    bot = q.get_bot()
    for k in [k for k, v in _T.items() if v["chat"] == q.message.chat_id]:   # an older unanswered prompt in this chat is obsolete now
        v = _T.pop(k)
        for mid in v["junk"]:
            await _del(bot, v["chat"], mid)
    m = await q.message.reply_text(text, **kw)
    _T[id(state)] = {"chat": q.message.chat_id, "dash": q.message.message_id, "junk": [m.message_id]}
    return m


async def err(msg, state, text, **kw):
    """Reply 'বুঝিনি …' to a wrong answer; both the wrong answer and this reply are deleted when a right answer arrives."""
    m = await msg.reply_text(text, **kw)
    t = _T.get(id(state))
    if t:
        t["junk"] += [msg.message_id, m.message_id]
    return m


async def finish(msg, state, text, reply_markup=None, parse_mode=None):
    """A right answer arrived (`msg` = the user's typed message): edit the original dashboard in place with `text` /
    `reply_markup`, then delete the prompt, any 'বুঝিনি' replies and the typed message. No record -> old behaviour."""
    bot = msg.get_bot()
    t = _T.pop(id(state), None)
    if not t:
        return await msg.reply_text(text, reply_markup=reply_markup, parse_mode=parse_mode)
    ok = False
    try:
        await bot.edit_message_text(text, chat_id=t["chat"], message_id=t["dash"], reply_markup=reply_markup, parse_mode=parse_mode)
        ok = True
    except BadRequest as e:
        if "not modified" in str(e).lower():
            ok = True                    # dashboard already shows exactly this
        else:
            log.warning("dashboard edit failed (%s) — sending a new one", e)
    except TelegramError as e:
        log.warning("dashboard edit failed (%s) — sending a new one", e)
    if not ok:                           # fallback: the old behaviour
        await msg.reply_text(text, reply_markup=reply_markup, parse_mode=parse_mode)
    for mid in t["junk"] + [msg.message_id]:
        await _del(bot, t["chat"], mid)
