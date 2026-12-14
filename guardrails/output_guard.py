import re
from urllib.parse import urlparse

ALLOWED_DOMAINS = {"example-food.com", "help.example-food.com"}     # allow-list of link domains

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
CARD = re.compile(r"(?<!\d)(?:\d{4}[\s-]?){3}\d{4}(?!\d)")
PHONE = re.compile(r"(?<!\d)(?:\+91[\s-]?)?(?:\d{10}|\d{5}[\s-]\d{5})(?!\d)")
URL = re.compile(r"(?:https?://|www\.)[^\s)\]>,]+", re.I)


def _allowed(url):
    u = url if url.lower().startswith("http") else "http://" + url
    host = (urlparse(u).hostname or "").lower()
    return any(host == d or host.endswith("." + d) for d in ALLOWED_DOMAINS)


def guard_output(text):
    """Mask personal data and remove links outside the allow-list."""
    out = EMAIL.sub("[email masked]", text)
    out = CARD.sub("[card number masked]", out)          # cards first so a 16-digit number is not read as a phone number
    out = PHONE.sub("[phone masked]", out)
    out = URL.sub(lambda m: m.group(0) if _allowed(m.group(0)) else "[link removed]", out)
    return out