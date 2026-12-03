from packer import dedup, est_tokens, jaccard, mmr_order, pack, tokens

CH = [
    {"id": "a", "score": 0.9, "text": "the cat sat on the mat"},
    {"id": "b", "score": 0.8, "text": "the cat sat on the mat today"},   # near-dup of a
    {"id": "c", "score": 0.7, "text": "quantum computing uses qubits"},   # different
]

def test_est_tokens():
    assert est_tokens("") == 1 and est_tokens("a" * 40) == 10

def test_jaccard():
    assert jaccard({"a", "b"}, {"b", "c"}) == 1 / 3
    assert jaccard(set(), set()) == 0.0

def test_dedup_drops_near_duplicate():
    out = dedup(CH)
    assert len(out) == 2 and out[0]["id"] == "a"

def test_dedup_keeps_distinct():
    assert any(c["id"] == "c" for c in dedup(CH))

def test_mmr_puts_diverse_early():
    order = mmr_order(CH, lam=0.5)
    assert order[0]["id"] == "a"
    assert order[1]["id"] == "c"   # diverse chunk beats the near-dup b

def test_pack_respects_budget():
    big = [{"id": str(i), "score": 1 - i / 10, "text": f"chunk {i} " + "word " * 30} for i in range(5)]
    r = pack(big, budget=est_tokens("word " * 30) + 5)
    assert r["tokens_used"] <= r["budget"] and len(r["chunks"]) == 1

def test_pack_overhead_counts():
    r = pack([{"id": "x", "score": 1, "text": "word " * 8}], budget=10, overhead=8)
    assert r["tokens_used"] == 8 and r["chunks"] == []

def test_pack_empty():
    assert pack([], 100)["chunks"] == []
