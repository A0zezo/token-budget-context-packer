# token-budget-context-packer

Pack retrieved chunks into a token budget: near-duplicate removal (Jaccard over token sets), MMR-style diverse ordering (relevance vs overlap with already-picked chunks), then greedy fill with per-chunk token estimates and a fixed overhead for the prompt scaffold.

## Real output (python demo.py, 6 chunks about RAG, one planted near-duplicate)

```
6 chunks, 140 est tokens total
after dedup: 5 chunks (dropped: ['b'])
mmr order: ['a', 'c', 'd', 'e', 'f']
budget  40: picked ['a'] tokens_used 24 dropped 4
budget  60: picked ['a', 'c'] tokens_used 49 dropped 3
budget  90: picked ['a', 'c', 'd'] tokens_used 72 dropped 2
```

## What the output shows

- Chunk b is a one-word variant of chunk a and gets dropped by dedup despite scoring 0.90.
- MMR keeps a first (highest score) then prefers diverse c over the near-dup.
- Tighter budgets drop the tail instead of truncating mid-chunk.

## Honest limits

- Diversity uses bag-of-words Jaccard, not embedding similarity; paraphrased duplicates survive.
- est_tokens (chars/4) is a heuristic. Wire in a real tokenizer before enforcing a hard model limit.

## Run

```
pip install -r requirements.txt
python demo.py
python -m pytest -q   # 8 tests
```
