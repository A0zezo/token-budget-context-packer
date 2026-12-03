"""Pack retrieved chunks into a token budget: dedup, MMR-style diversity, priority order."""
from __future__ import annotations
import re
from collections import Counter


def est_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def dedup(chunks: list[dict], sim: float = 0.7) -> list[dict]:
    kept, kept_toks = [], []
    for c in sorted(chunks, key=lambda c: -c.get("score", 0)):
        t = tokens(c["text"])
        if all(jaccard(t, kt) < sim for kt in kept_toks):
            kept.append(c); kept_toks.append(t)
    return kept


def mmr_order(chunks: list[dict], lam: float = 0.7) -> list[dict]:
    """Greedy max-marginal-relevance ordering by score vs overlap with already-picked chunks."""
    remaining = list(chunks)
    toks = {id(c): tokens(c["text"]) for c in remaining}
    picked, picked_toks = [], []
    while remaining:
        best, best_v = None, None
        for c in remaining:
            rel = c.get("score", 0)
            red = max((jaccard(toks[id(c)], pt) for pt in picked_toks), default=0.0)
            v = lam * rel - (1 - lam) * red
            if best_v is None or v > best_v:
                best, best_v = c, v
        picked.append(best); picked_toks.append(toks[id(best)])
        remaining.remove(best)
    return picked


def pack(chunks: list[dict], budget: int, overhead: int = 0) -> dict:
    """chunks: [{'text', 'score'}]. Returns selected chunks in order plus usage stats."""
    ordered = mmr_order(dedup(chunks))
    picked, used = [], overhead
    for c in ordered:
        t = est_tokens(c["text"])
        if used + t <= budget:
            picked.append(c); used += t
    return {"chunks": picked, "tokens_used": used, "budget": budget,
            "dropped": len(ordered) - len(picked)}
