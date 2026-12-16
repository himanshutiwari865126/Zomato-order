"""Mask personal data and remove links to domains that are not allowed."""
import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {"zomato.com"}

_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)")
_MOBILE = re.compile(r"(?<!\d)(?:\+91[ -]?)?\d{5}[ -]?\d{5}(?!\d)")
_LINK = re.compile(r"(?:https?://|www\.)[^\s<>\"')]+", re.IGNORECASE)


def _check_link(match) -> str:
    url = match.group(0).rstrip(".,;:!?")
    trailing = match.group(0)[len(url):]
    host = (urlparse(url if "://" in url else "//" + url).hostname or "").lower()
    ok = any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)
    return (url if ok else "[link removed]") + trailing


def guard_output(text: str) -> str:
    text = _LINK.sub(_check_link, text)
    text = _EMAIL.sub("[email masked]", text)
    text = _CARD.sub("[card masked]", text)
    return _MOBILE.sub("[phone masked]", text)
