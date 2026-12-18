"""Lexical URL features (used by training AND the dashboard)."""
import math, re
from collections import Counter
from urllib.parse import urlparse

SUSPICIOUS = ["login", "verify", "update", "secure", "account", "bank", "confirm",
              "paypal", "signin", "password", "free", "bonus", "webscr", "wallet", "support"]
SHORTENERS = ["bit.ly", "tinyurl", "goo.gl", "t.co", "ow.ly", "is.gd", "buff.ly", "cutt.ly"]


def _entropy(s):
    if not s:
        return 0.0
    c = Counter(s)
    return -sum(v / len(s) * math.log2(v / len(s)) for v in c.values())


def url_features(url):
    url = str(url).strip()
    full = url if "://" in url else "http://" + url
    try:
        p = urlparse(full)
    except ValueError:  # malformed URLs, e.g. stray [ ] look like a broken IPv6 address
        p = urlparse(full.replace("[", "").replace("]", ""))
    host, path, query = p.netloc.lower(), p.path, p.query
    low = url.lower()
    return {
        "url_len": len(url),
        "host_len": len(host),
        "path_len": len(path),
        "query_len": len(query),
        "dots": url.count("."),
        "hyphens": url.count("-"),
        "underscores": url.count("_"),
        "digits": sum(c.isdigit() for c in url),
        "digit_ratio": sum(c.isdigit() for c in url) / max(len(url), 1),
        "letters": sum(c.isalpha() for c in url),
        "at": url.count("@"),
        "question": url.count("?"),
        "equals": url.count("="),
        "amp": url.count("&"),
        "slashes": url.count("/"),
        "percent": url.count("%"),
        "has_https": int(p.scheme == "https"),
        "has_ip": int(bool(re.fullmatch(r"(\d{1,3}\.){3}\d{1,3}(:\d+)?", host))),
        "has_port": int(":" in host),
        "subdomains": max(host.count(".") - 1, 0),
        "susp_words": sum(w in low for w in SUSPICIOUS),
        "shortener": int(any(s in host for s in SHORTENERS)),
        "tld_len": len(host.split(".")[-1]) if "." in host else 0,
        "double_slash_path": int("//" in path),
        "entropy": _entropy(url),
    }
