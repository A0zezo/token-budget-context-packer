from packer import dedup, est_tokens, mmr_order, pack

chunks = [
    {"id": "a", "score": 0.95, "text": "RAG combines a retriever with a generator. The retriever fetches relevant passages from a corpus."},
    {"id": "b", "score": 0.90, "text": "RAG combines a retriever with a generator. The retriever fetches relevant passages from a document corpus."},  # near-dup of a
    {"id": "c", "score": 0.85, "text": "Chunk size matters: small chunks improve precision, large chunks preserve context for the generator."},
    {"id": "d", "score": 0.80, "text": "A hybrid of BM25 and dense embeddings usually beats either retriever alone on mixed queries."},
    {"id": "e", "score": 0.75, "text": "Rerankers rescore the top retrieved passages with a cross encoder for better ordering."},
    {"id": "f", "score": 0.70, "text": "Evaluation needs a labelled set of questions with gold passages to measure recall at k."},
]
print(f"{len(chunks)} chunks, {sum(est_tokens(c['text']) for c in chunks)} est tokens total")
dd = dedup(chunks)
print(f"after dedup: {len(dd)} chunks (dropped: {[c['id'] for c in chunks if c not in dd]})")
order = mmr_order(dd)
print("mmr order:", [c["id"] for c in order])
for budget in (40, 60, 90):
    r = pack(chunks, budget)
    print(f"budget {budget:>3}: picked {[c['id'] for c in r['chunks']]} tokens_used {r['tokens_used']} dropped {r['dropped']}")
