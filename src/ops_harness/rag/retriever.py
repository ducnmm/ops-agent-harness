from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import httpx

from ops_harness.models import KnowledgeChunkHit

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9._-]*")
_STOPWORDS = frozenset(
    {
        "the", "a", "an", "is", "are", "was", "were", "be", "to", "of", "in",
        "on", "for", "with", "and", "or", "if", "at", "by", "from", "as", "it",
        "that", "this", "not", "do", "does", "what", "how", "when", "can",
    }
)


def tokenize(text: str) -> list[str]:
    raw = _TOKEN_RE.findall(text.lower())
    tokens: list[str] = []
    for tok in raw:
        if tok in _STOPWORDS:
            continue
        tokens.append(tok)
        # Also split hyphenated slugs (e.g. "payment-api" -> "payment", "api") for recall
        if "-" in tok:
            for part in tok.split("-"):
                if part and part not in _STOPWORDS:
                    tokens.append(part)
    return tokens


@dataclass(frozen=True)
class KBChunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    category: str
    service: str
    tags: tuple[str, ...]
    text: str
    tokens: tuple[str, ...]


def chunk_document(doc: dict) -> list[KBChunk]:
    """Split a Markdown knowledge-base document by `## Heading` sections."""
    content: str = doc.get("content", "")
    sections = re.split(r"(?m)^##\s+", content.strip())
    chunks: list[KBChunk] = []
    tags = tuple(doc.get("tags") or [])
    meta_prefix = f"{doc['title']} {doc.get('service', '')} {' '.join(tags)}"

    for idx, block in enumerate(sections):
        block = block.strip()
        if not block:
            continue
        lines = block.splitlines()
        if len(lines) > 1 and not content.strip().startswith(lines[0]):
            section_name = lines[0].strip()
            body = "\n".join(lines[1:]).strip()
        elif block and idx > 0:
            section_name = lines[0].strip()
            body = "\n".join(lines[1:]).strip() or section_name
        else:
            section_name = "Overview"
            body = block

        # Boost title/service/tags tokens gently by repeating metadata once
        searchable = f"{meta_prefix} {meta_prefix} {section_name} {body}"
        chunks.append(
            KBChunk(
                chunk_id=f"{doc['doc_id']}#{idx}",
                doc_id=doc["doc_id"],
                title=doc["title"],
                section=section_name,
                category=doc.get("category", "runbook"),
                service=doc.get("service", "global"),
                tags=tags,
                text=body,
                tokens=tuple(tokenize(searchable)),
            )
        )
    return chunks


_CATALOG_QUERY_RE = re.compile(
    r"^\s*(?:"
    r"(?:all|list|catalog|overview|index|runbooks?|docs?|documents?|policies|knowledge\s*base)|"
    r"(?:all|list|show|what(?:\s+are)?|get|available)\s+(?:all\s+)?(?:the\s+)?(?:available\s+|internal\s+)?"
    r"(?:runbooks?|docs?|documents?|policies|knowledge\s*base)(?:\s+(?:available|exist|do\s+we\s+have))?|"
    r"(?:(?:hiện\s+tại\s+)?(?:có\s+những|danh\s*mục|liệt\s*kê|tất\s+cả)\s+(?:tài\s*liệu|runbooks?|docs?)|tài\s*liệu).*"
    r")\s*\??\s*$",
    re.IGNORECASE,
)


class KnowledgeBaseRetriever:
    """Zero-infra Local BM25 RAG retriever with optional OpenAI-compatible Hybrid RRF."""

    def __init__(
        self,
        kb_path: Path,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        embedding_api_key: str = "",
        embedding_base_url: str = "https://api.openai.com/v1",
        embedding_model: str = "text-embedding-3-small",
    ) -> None:
        self.kb_path = Path(kb_path)
        self.k1 = k1
        self.b = b
        self.embedding_api_key = embedding_api_key
        self.embedding_base_url = embedding_base_url.rstrip("/")
        self.embedding_model = embedding_model

        self.documents: list[dict] = []
        self.chunks: list[KBChunk] = []
        self._doc_freqs: Counter[str] = Counter()
        self._chunk_tfs: list[Counter[str]] = []
        self._avg_len: float = 0.0
        self._chunk_embeddings: list[list[float]] | None = None

        self._load_and_index()

    def _load_and_index(self) -> None:
        if not self.kb_path.exists():
            raise FileNotFoundError(f"Knowledge base dataset not found: {self.kb_path}")

        with self.kb_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                doc = json.loads(line)
                self.documents.append(
                    {
                        "doc_id": doc["doc_id"],
                        "title": doc["title"],
                        "category": doc.get("category", "runbook"),
                        "service": doc.get("service", "global"),
                        "tags": doc.get("tags") or [],
                    }
                )
                self.chunks.extend(chunk_document(doc))

        if not self.chunks:
            return

        total_len = 0
        for ch in self.chunks:
            tf = Counter(ch.tokens)
            self._chunk_tfs.append(tf)
            total_len += len(ch.tokens)
            for term in tf.keys():
                self._doc_freqs[term] += 1
        self._avg_len = total_len / len(self.chunks)

    def list_documents(self) -> list[dict]:
        """Return ordered catalog metadata for all indexed knowledge-base documents."""
        return list(self.documents)

    def _bm25_scores(self, query: str) -> list[tuple[int, float]]:
        q_tokens = tokenize(query)
        if not q_tokens or not self.chunks:
            return []

        n_docs = len(self.chunks)
        scores: list[tuple[int, float]] = []
        for idx, ch in enumerate(self.chunks):
            tf = self._chunk_tfs[idx]
            dl = len(ch.tokens) or 1
            score = 0.0
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                df = self._doc_freqs.get(term, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self._avg_len))
                score += idf * ((freq * (self.k1 + 1.0)) / denom)
            if score > 0:
                scores.append((idx, score))

        scores.sort(key=lambda item: item[1], reverse=True)
        return scores

    async def _fetch_embeddings(self, texts: list[str]) -> list[list[float]]:
        headers = {
            "Authorization": f"Bearer {self.embedding_api_key}",
            "Content-Type": "application/json",
        }
        payload = {"model": self.embedding_model, "input": texts}
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(f"{self.embedding_base_url}/embeddings", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()["data"]
            data.sort(key=lambda item: item["index"])
            return [item["embedding"] for item in data]

    @staticmethod
    def _cosine(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a)) or 1e-9
        nb = math.sqrt(sum(y * y for y in b)) or 1e-9
        return dot / (na * nb)

    async def search(self, query: str, top_k: int = 3) -> tuple[Literal["bm25", "hybrid_rrf"], list[KnowledgeChunkHit]]:
        # Support general catalog/overview queries (e.g. "all runbooks", "list docs", "tài liệu")
        if _CATALOG_QUERY_RE.match(query.strip()):
            total = len(self.documents)
            catalog_hits = [
                KnowledgeChunkHit(
                    doc_id=d["doc_id"],
                    title=d["title"],
                    section="Catalog",
                    category=d["category"],
                    service=d["service"],
                    score=1.0,
                    snippet=(
                        f"Catalog {idx}/{total} | Service: {d['service']} | "
                        f"Category: {d['category']} | Tags: {', '.join(d['tags'])}"
                    ),
                )
                for idx, d in enumerate(self.documents[:top_k], start=1)
            ]
            return "bm25", catalog_hits

        bm25_ranked = self._bm25_scores(query)
        mode: Literal["bm25", "hybrid_rrf"] = "bm25"

        final_ranked: list[tuple[int, float]] = bm25_ranked
        if self.embedding_api_key and self.chunks:
            try:
                if self._chunk_embeddings is None:
                    corpus = [f"{c.title} | {c.section}\n{c.text}" for c in self.chunks]
                    self._chunk_embeddings = await self._fetch_embeddings(corpus)
                q_vec = (await self._fetch_embeddings([query]))[0]
                vec_ranked = sorted(
                    [(i, self._cosine(q_vec, emb)) for i, emb in enumerate(self._chunk_embeddings)],
                    key=lambda x: x[1],
                    reverse=True,
                )
                # Reciprocal Rank Fusion (k=60)
                rrf: dict[int, float] = {}
                for rank, (idx, _) in enumerate(bm25_ranked[:20], start=1):
                    rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + rank)
                for rank, (idx, _) in enumerate(vec_ranked[:20], start=1):
                    rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (60.0 + rank)
                final_ranked = sorted(rrf.items(), key=lambda x: x[1], reverse=True)
                mode = "hybrid_rrf"
            except Exception:
                # Graceful degradation to deterministic local BM25
                mode = "bm25"
                final_ranked = bm25_ranked

        hits: list[KnowledgeChunkHit] = []
        seen_doc_sections: set[tuple[str, str]] = set()
        for idx, score in final_ranked:
            ch = self.chunks[idx]
            key = (ch.doc_id, ch.section)
            if key in seen_doc_sections:
                continue
            seen_doc_sections.add(key)
            hits.append(
                KnowledgeChunkHit(
                    doc_id=ch.doc_id,
                    title=ch.title,
                    section=ch.section,
                    category=ch.category,
                    service=ch.service,
                    score=round(score, 4),
                    snippet=ch.text[:450],
                )
            )
            if len(hits) >= top_k:
                break

        return mode, hits
