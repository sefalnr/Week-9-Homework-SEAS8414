import math, re, pandas as pd

_ALLOWED = "abcdefghijklmnopqrstuvwxyz0123456789-"
_RX = re.compile(r"[^a-z0-9-]")

def featurize_domain(domain: str) -> pd.DataFrame:
    d = (domain or "").strip().lower()
    d = _RX.sub("", d) or "-"
    length = len(d)
    freqs = {}
    for ch in d:
        if ch in _ALLOWED:
            freqs[ch] = freqs.get(ch, 0) + 1
    total = sum(freqs.values()) or 1
    probs = [c/total for c in freqs.values()]
    entropy = -sum(p * math.log2(p) for p in probs) if probs else 0.0
    return pd.DataFrame([{"length": float(length), "entropy": float(entropy)}])
