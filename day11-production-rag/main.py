import hashlib
import re
from typing import Any
import chromadb
from google import genai
from google.genai import types
from pydantic import BaseModel, Field
from rank_bm25 import BM25Okapi

client = genai.Client(
    http_options=types.HttpOptions(
        retry_options=types.HttpRetryOptions(attempts=4, initial_delay=2.0)
    )
)

MODEL = "gemini-3.5-flash-lite"

# Persistent local ChromaDB (SQLite-backed on disk)
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="company_kb_v2")


# 1. Pydantic schemas for Stage-2 Reranking & Verified Citations
class RerankResult(BaseModel):
    ranked_ids: list[str] = Field(
        description="Candidate chunk IDs ordered from MOST relevant to LEAST relevant for the question."
    )
    reason: str = Field(
        description="One short sentence explaining why the top chunk won."
    )


class CitedAnswer(BaseModel):
    answer: str = Field(
        description="Concise answer grounded strictly in the provided chunks. Say if the chunks do not contain the answer."
    )
    used_chunk_ids: list[str] = Field(
        description="Exact chunk IDs (e.g. 'billing_refund#c0') directly supporting the answer."
    )


# 2. Helpers: Tokenizing (keeps error codes intact), Overlapping Chunks, Hashing
def tokenize_for_bm25(text: str) -> list[str]:
    # Keeps underscores so codes like ERR_409_LOCK stay as one exact token
    return re.findall(r"[a-z0-9]+", text.lower())


def chunk_text(text: str, chunk_size: int = 35, overlap: int = 8) -> list[str]:
    words = text.split()
    if not words:
        return []
    step = max(1, chunk_size - overlap)
    chunks: list[str] = []
    for start in range(0, len(words), step):
        piece = " ".join(words[start : start + chunk_size]).strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(words):
            break
    return chunks


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


# 3. Incremental Document Sync (Hash -> Delete Stale -> Upsert)
def sync_document(doc_id: str, text: str, base_meta: dict[str, Any]) -> None:
    doc_hash = hash_text(text)
    existing = collection.get(where={"doc_id": doc_id}, include=["metadatas"])
    existing_ids = existing.get("ids") or []
    existing_metas = existing.get("metadatas") or []

    if existing_ids and all(m.get("doc_hash") == doc_hash for m in existing_metas):
        print(f"[sync] SKIP '{doc_id}' (unchanged, hash={doc_hash})")
        return

    if existing_ids:
        collection.delete(where={"doc_id": doc_id})
        print(f"[sync] DELETED {len(existing_ids)} stale chunk(s) for '{doc_id}'")

    chunks = chunk_text(text)
    ids = [f"{doc_id}#c{i}" for i in range(len(chunks))]
    metadatas = [
        {**base_meta, "doc_id": doc_id, "chunk_index": i, "doc_hash": doc_hash}
        for i in range(len(chunks))
    ]
    collection.upsert(ids=ids, documents=chunks, metadatas=metadatas)
    print(f"[sync] UPSERTED {len(chunks)} chunk(s) for '{doc_id}' (hash={doc_hash})")


# 4. Hybrid Search (Metadata Pre-Filter + Dense Vector + BM25 + RRF)
def hybrid_search(
    query: str, department: str, candidate_k: int = 5, rrf_k: int = 60
) -> list[dict[str, Any]]:
    where_filter = {"department": department}

    # Fetch filtered pool once so BM25 respects the EXACT same metadata filter as Chroma
    pool = collection.get(where=where_filter, include=["documents", "metadatas"])
    pool_ids = pool.get("ids") or []
    pool_docs = pool.get("documents") or []
    pool_metas = pool.get("metadatas") or []

    if not pool_ids:
        return []

    lookup = {
        cid: {"id": cid, "text": doc, "metadata": meta}
        for cid, doc, meta in zip(pool_ids, pool_docs, pool_metas)
    }

    # Leg A: Dense vector search via Chroma
    dense_res = collection.query(
        query_texts=[query],
        n_results=min(candidate_k, len(pool_ids)),
        where=where_filter,
        include=["documents", "metadatas", "distances"],
    )
    dense_ids: list[str] = dense_res["ids"][0] if dense_res.get("ids") else []

    # Leg B: Sparse lexical search via BM25Okapi
    tokenized_corpus = [tokenize_for_bm25(doc) for doc in pool_docs]
    bm25 = BM25Okapi(tokenized_corpus)
    scores = bm25.get_scores(tokenize_for_bm25(query))
    bm25_ranked = sorted(
        [(pool_ids[i], float(score)) for i, score in enumerate(scores) if score > 0],
        key=lambda item: item[1],
        reverse=True,
    )[:candidate_k]
    bm25_ids = [cid for cid, _ in bm25_ranked]

    # Merge both ranked lists with Reciprocal Rank Fusion (equal weights to start)
    rrf_scores: dict[str, float] = {}
    for rank, cid in enumerate(dense_ids):
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (rrf_k + rank))
    for rank, cid in enumerate(bm25_ids):
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (rrf_k + rank))

    merged = sorted(rrf_scores.items(), key=lambda item: item[1], reverse=True)[
        :candidate_k
    ]
    results: list[dict[str, Any]] = []
    for cid, score in merged:
        item = dict(lookup[cid])
        item["rrf_score"] = round(score, 5)
        item["in_dense"] = cid in dense_ids
        item["in_bm25"] = cid in bm25_ids
        results.append(item)
    return results


# 5. Stage-2 Reranking (Gemini + Pydantic over top hybrid candidates)
def rerank_candidates(
    query: str, candidates: list[dict[str, Any]], top_n: int = 2
) -> list[dict[str, Any]]:
    if len(candidates) <= top_n:
        return candidates

    formatted = "\n\n".join(f"[{c['id']}] {c["text"]}" for c in candidates)
    prompt = f"""You are a search reranker.
Order the candidate chunk IDs by how directly they answer the user's question.

Question: {query}

Candidates:
{formatted}
"""
    res = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json", response_schema=RerankResult
        ),
    )
    verdict = RerankResult.model_validate_json(res.text)
    by_id = {c["id"]: c for c in candidates}

    ordered: list[dict[str, Any]] = []
    for cid in verdict.ranked_ids:
        if cid in by_id and by_id[cid] not in ordered:
            ordered.append(by_id[cid])

    # Fallback: fill remaining slots using original RRF order
    for c in candidates:
        if c not in ordered:
            ordered.append(c)

    print(f"[Rerank] top pick -> {ordered[0]['id']} ({verdict.reason})")
    return ordered[:top_n]


# 6. Answer Generation with Verified Citations
def answer_with_citations(query: str, top_chunks: list[dict[str, Any]]) -> None:
    if not top_chunks:
        print("AI: no matching documents found for your department filter")
        return

    chunk_lookup = {c["id"]: c for c in top_chunks}
    context_block = "\n\n".join(
        f"[{c['id']}] (source: {c['metadata']['source']}, v{c['metadata']['version']})\n{c['text']}"
        for c in top_chunks
    )

    prompt = f"""Answer the question using ONLY the context chunks below.
List the exact chunk IDs you relied on in used_chunk_ids.
If part of the question is not covered by the chunks, clearly state that it is not covered.

Question: {query}

Context:
{context_block}
"""
    res = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json", response_schema=CitedAnswer
        ),
    )
    result = CitedAnswer.model_validate_json(res.text)

    # Verify every cited ID actually came from retrieved context
    valid_ids = [
        cid for cid in dict.fromkeys(result.used_chunk_ids) if cid in chunk_lookup
    ]
    dropped_ids = [
        cid for cid in dict.fromkeys(result.used_chunk_ids) if cid not in chunk_lookup
    ]

    print(f"AI: {result.answer}")
    if valid_ids:
        print("citations (verified):")
        for cid in valid_ids:
            meta = chunk_lookup[cid]["metadata"]
            print(
                f"  - [{cid}] {meta['source']} (v{meta['version']}, dept={meta['department']})"
            )
    if dropped_ids:
        print(f"    [Guard] dropped unverified citations ID(s): {dropped_ids}")


# 7. Demo: Sync -> Update v1 to v2 -> Test Hybrid + Metadata + Rerank + Citations
if __name__ == "__main__":
    print("=== step 1: initial document sync ===")
    sync_document(
        doc_id="billing_refund",
        text=(
            "Refund Policy v1: Customers may request a full refund within 30 days of purchase "
            "using their order receipt. Refunds return to the original payment method within 7 business days."
        ),
        base_meta={
            "source": "refund_policy.pdf",
            "department": "billing",
            "version": 1,
        },
    )
    sync_document(
        doc_id="eng_errors",
        text=(
            "Internal API Runbook: Service restarts normally clear transient 503 warnings. "
            "Error code ERR_409_LOCK indicates a stale distributed deployment lock in Redis; "
            "resolve ERR_409_LOCK by running lock-cleanup --force after checking no active migration is running. "
            "For local VPN resets, run vpn-cli renew-token from the corporate terminal."
        ),
        base_meta={
            "source": "api_runbook.pdf",
            "department": "engineering",
            "version": 1,
        },
    )

    print("\n=== step 2: update refund policy (v1 -> v2) ===")
    sync_document(
        doc_id="billing_refund",
        text=(
            "Refund Policy v2: Customers may request a full refund within 14 days of purchase "
            "using their order receipt. Express UPI refunds settle within 3 business days; card refunds take 7 days."
        ),
        base_meta={
            "source": "refund_policy.pdf",
            "department": "billing",
            "version": 2,
        },
    )

    print("\n=== step 3: run filtered hybrid + reranked queries ===")
    test_cases = [
        ("How do I fix ERR_409_LOCK?", "engineering"),
        ("How many days do I have for a refund?", "billing"),
        ("Can I get a refund and reset my VPN token?", "billing"),
    ]

    for question, dept in test_cases:
        print(f"\n--- Q: {question} | filter: department='{dept}' ---")
        candidates = hybrid_search(question, department=dept, candidate_k=5)
        for c in candidates:
            legs = "+".join(
                name
                for name, hit in [("dense", c["in_dense"]), ("bm25", c["in_bm25"])]
                if hit
            )
            print(f"    [RRF {c['rrf_score']:.5f} | {legs}] {c["id"]}")
        top_chunks = rerank_candidates(question, candidates, top_n=2)
        answer_with_citations(question, top_chunks)
