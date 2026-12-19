"""Hybrid retrieval: BM25 + TF-IDF (word & char n-grams) + optional Gemini vectors + GraphRAG + RRF."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

from solution.config import MODULE_NOTE_IDS, MODULES_DIR, Settings
from solution.knowledge_graph import build_knowledge_graph, infer_module, query_knowledge_graph
from solution.llm import GeminiClient, GeminiError
from solution.security import extract_error_codes, extract_technical_components, split_kb_solution

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
        "has", "have", "in", "is", "it", "its", "of", "on", "or", "that", "the",
        "this", "to", "was", "were", "will", "with", "we", "our", "you", "your",
        "they", "their", "them", "been", "being", "can", "could", "should", "would",
        "into", "than", "then", "also", "very", "just", "only", "still", "some",
        "any", "all", "one", "two", "please", "pls", "help", "need", "issue",
        "problem", "since", "after", "before", "when", "what", "who", "how",
    }
)


def tokenize(text: str) -> list[str]:
    """Domain-aware tokenizer keeping error codes and splitting sub-tokens too."""
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall((text or "").lower()):
        if raw in _STOPWORDS or len(raw) <= 1:
            continue
        tokens.append(raw)
        if "-" in raw or "_" in raw:
            for part in re.split(r"[-_]", raw):
                if len(part) > 1 and part not in _STOPWORDS:
                    tokens.append(part)
    return tokens


def char_ngrams(text: str, n_min: int = 3, n_max: int = 4) -> list[str]:
    """Character n-grams for typo tolerance and partial-word matching."""
    cleaned = re.sub(r"\s+", " ", (text or "").lower()).strip()
    if len(cleaned) < n_min:
        return [cleaned] if cleaned else []
    grams: list[str] = []
    for n in range(n_min, n_max + 1):
        for i in range(len(cleaned) - n + 1):
            gram = cleaned[i : i + n]
            if "  " not in gram:
                grams.append(gram)
    return grams


def _tfidf_vector(counts: Counter[str], idf: dict[str, float]) -> dict[str, float]:
    vec: dict[str, float] = {}
    norm_sq = 0.0
    for term, tf in counts.items():
        w_idf = idf.get(term)
        if w_idf is None:
            continue
        val = (1.0 + math.log(tf)) * w_idf
        vec[term] = val
        norm_sq += val * val
    if norm_sq > 0:
        norm = math.sqrt(norm_sq)
        for term in vec:
            vec[term] /= norm
    return vec


def _cosine_sparse(a: dict[str, float], b: dict[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(val * b.get(k, 0.0) for k, val in a.items())


def _cosine_dense(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def load_module_notes(modules_dir: Path = MODULES_DIR) -> list[dict[str, Any]]:
    """Load the 5 informal support module notes deterministically."""
    notes: list[dict[str, Any]] = []
    for module_name in sorted(MODULE_NOTE_IDS):
        note_path = modules_dir / f"{module_name}.txt"
        if not note_path.is_file():
            continue
        text = note_path.read_text(encoding="utf-8").strip()
        notes.append(
            {
                "id": MODULE_NOTE_IDS[module_name],
                "source_type": "module_note",
                "module": module_name,
                "text": text,
                "title": f"{module_name} module support notes",
            }
        )
    return notes


def _ticket_index_text(ticket: dict[str, Any]) -> str:
    parts = [
        str(ticket.get("subject") or ""),
        str(ticket.get("description") or ""),
        str(ticket.get("attachments_text") or ""),
        str(ticket.get("root_cause") or ""),
        str(ticket.get("solution") or ""),
        " ".join(str(s) for s in (ticket.get("resolution_steps") or [])),
        " ".join(str(c) for c in (ticket.get("error_codes") or [])),
        " ".join(str(k) for k in (ticket.get("config_keys") or [])),
    ]
    return "\n".join(p for p in parts if p.strip())


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def build_index(
    tickets_path: Path,
    index_dir: Path,
    settings: Settings,
    llm_client: GeminiClient | None = None,
    modules_dir: Path = MODULES_DIR,
) -> dict[str, Any]:
    """Deterministically build and persist hybrid + knowledge graph index."""
    if "practice" in tickets_path.name.lower():
        raise ValueError(
            "Refusing to index a practice/evaluation file. Index past_tickets.json only."
        )

    raw_tickets = json.loads(tickets_path.read_text(encoding="utf-8"))
    raw_tickets = sorted(raw_tickets, key=lambda x: x["ticket_id"])
    module_notes = load_module_notes(modules_dir)

    documents: list[dict[str, Any]] = []
    for t in raw_tickets:
        full_text = _ticket_index_text(t)
        safe_sol, dev_sol = split_kb_solution(
            str(t.get("solution") or ""),
            str(t.get("resolved_by_role") or "support"),
        )
        codes = sorted(set((t.get("error_codes") or []) + extract_error_codes(full_text)))
        inferred_mod = infer_module(full_text, error_codes=codes, portal_module=t.get("module"))
        documents.append(
            {
                "id": t["ticket_id"],
                "source_type": "ticket",
                "module": inferred_mod,
                "portal_module": t.get("module"),
                "resolved_by_role": t.get("resolved_by_role") or "support",
                "error_codes": codes,
                "config_keys": sorted(set(t.get("config_keys") or [])),
                "subject": str(t.get("subject") or ""),
                "description": str(t.get("description") or ""),
                "root_cause": str(t.get("root_cause") or ""),
                "solution": str(t.get("solution") or ""),
                "safe_solution": safe_sol,
                "dev_solution": dev_sol,
                "resolution_steps": [str(s) for s in (t.get("resolution_steps") or [])],
                "text": full_text,
                "hash": _content_hash(full_text),
            }
        )

    for note in module_notes:
        documents.append(
            {
                "id": note["id"],
                "source_type": "module_note",
                "module": note["module"],
                "portal_module": note["module"],
                "resolved_by_role": "functional",
                "error_codes": [],
                "config_keys": [],
                "subject": note["title"],
                "description": note["text"],
                "root_cause": "",
                "solution": note["text"],
                "safe_solution": note["text"],
                "dev_solution": "",
                "resolution_steps": [],
                "text": note["text"],
                "hash": _content_hash(note["text"]),
            }
        )

    documents.sort(key=lambda d: d["id"])

    # --- BM25 stats ---
    n_docs = len(documents)
    doc_tokens: dict[str, list[str]] = {}
    doc_tf: dict[str, dict[str, int]] = {}
    df_word: Counter[str] = Counter()
    doc_lens: dict[str, int] = {}
    for doc in documents:
        toks = tokenize(doc["text"])
        doc_tokens[doc["id"]] = toks
        doc_lens[doc["id"]] = len(toks)
        tf = Counter(toks)
        doc_tf[doc["id"]] = dict(sorted(tf.items()))
        for term in tf:
            df_word[term] += 1

    avgdl = sum(doc_lens.values()) / n_docs if n_docs else 1.0
    idf_word = {
        term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
        for term, freq in sorted(df_word.items())
    }

    # --- Char n-gram TF-IDF stats (typo resilience) ---
    df_char: Counter[str] = Counter()
    doc_char_tf: dict[str, Counter[str]] = {}
    for doc in documents:
        ct = Counter(char_ngrams(doc["text"], 3, 4))
        doc_char_tf[doc["id"]] = ct
        for g in ct:
            df_char[g] += 1
    idf_char = {
        g: math.log((1.0 + n_docs) / (1.0 + freq)) + 1.0
        for g, freq in sorted(df_char.items())
        if freq >= 1
    }

    # --- Knowledge graph ---
    graph = build_knowledge_graph(raw_tickets, module_notes)

    index_dir.mkdir(parents=True, exist_ok=True)
    index_data = {
        "schema_version": "1.0",
        "n_documents": n_docs,
        "n_tickets": len(raw_tickets),
        "n_module_notes": len(module_notes),
        "avgdl": round(avgdl, 6),
        "doc_lens": dict(sorted(doc_lens.items())),
        "doc_tf": dict(sorted(doc_tf.items())),
        "idf_word": {k: round(v, 6) for k, v in idf_word.items()},
        "idf_char": {k: round(v, 6) for k, v in idf_char.items()},
        "documents": documents,
        "graph": graph,
    }
    index_path = index_dir / "index.json"
    index_path.write_text(
        json.dumps(index_data, indent=2, sort_keys=True, ensure_ascii=False),
        encoding="utf-8",
    )

    # --- Optional Gemini dense embeddings (repeatable: reuses unchanged hashes) ---
    emb_count = 0
    emb_path = index_dir / "embeddings.json"
    existing_embs: dict[str, dict[str, Any]] = {}
    if emb_path.is_file():
        try:
            old = json.loads(emb_path.read_text(encoding="utf-8"))
            if old.get("model") == settings.gemini_embedding_model:
                existing_embs = old.get("vectors", {})
        except (json.JSONDecodeError, OSError):
            existing_embs = {}

    if llm_client and llm_client.available and settings.enable_embeddings:
        vectors: dict[str, dict[str, Any]] = {}
        for doc in documents:
            did = doc["id"]
            h = doc["hash"]
            if did in existing_embs and existing_embs[did].get("hash") == h:
                vectors[did] = existing_embs[did]
                emb_count += 1
                continue
            try:
                vec, _, _ = llm_client.embed_text(doc["text"])
                vectors[did] = {"hash": h, "values": vec}
                emb_count += 1
            except GeminiError:
                # Gracefully continue with sparse + graph retrieval if embedding fails
                break
        if vectors:
            emb_path.write_text(
                json.dumps(
                    {
                        "model": settings.gemini_embedding_model,
                        "vectors": dict(sorted(vectors.items())),
                    },
                    sort_keys=True,
                ),
                encoding="utf-8",
            )

    return {
        "index_path": str(index_path),
        "n_tickets": len(raw_tickets),
        "n_module_notes": len(module_notes),
        "graph_nodes": graph["nodes_count"],
        "embeddings_stored": emb_count,
    }


class HybridRetriever:
    """Loads persisted index and performs RRF hybrid search across sparse, dense, and graph signals."""

    def __init__(self, index_dir: Path, settings: Settings):
        self.index_dir = index_dir
        self.settings = settings
        index_path = index_dir / "index.json"
        if not index_path.is_file():
            raise FileNotFoundError(
                f"Search index not found at {index_path}. Run: "
                "python -m solution index --tickets data/tickets/past_tickets.json"
            )
        self.data = json.loads(index_path.read_text(encoding="utf-8"))
        self.docs: dict[str, dict[str, Any]] = {
            d["id"]: d for d in self.data["documents"]
        }
        self.ticket_ids: set[str] = {
            d["id"] for d in self.data["documents"] if d["source_type"] == "ticket"
        }
        self.note_ids: set[str] = {
            d["id"] for d in self.data["documents"] if d["source_type"] == "module_note"
        }
        self.valid_kb_ids: set[str] = self.ticket_ids | self.note_ids
        self.idf_word: dict[str, float] = self.data["idf_word"]
        self.idf_char: dict[str, float] = self.data["idf_char"]
        self.avgdl: float = float(self.data["avgdl"] or 1.0)
        self.graph: dict[str, Any] = self.data["graph"]

        # Precompute word/char TF-IDF sparse vectors in memory for sub-10ms search
        self._word_vecs: dict[str, dict[str, float]] = {
            did: _tfidf_vector(Counter(tf), self.idf_word)
            for did, tf in self.data["doc_tf"].items()
        }
        self._char_vecs: dict[str, dict[str, float]] = {
            did: _tfidf_vector(Counter(char_ngrams(d["text"], 3, 4)), self.idf_char)
            for did, d in self.docs.items()
        }

        # Load optional Gemini dense vectors
        self._dense_vecs: dict[str, list[float]] = {}
        self._dense_model: str = ""
        emb_path = index_dir / "embeddings.json"
        if emb_path.is_file() and settings.enable_embeddings:
            try:
                emb = json.loads(emb_path.read_text(encoding="utf-8"))
                self._dense_model = emb.get("model", "")
                self._dense_vecs = {
                    did: item["values"] for did, item in emb.get("vectors", {}).items()
                }
            except (json.JSONDecodeError, OSError):
                self._dense_vecs = {}

    def _bm25_scores(self, query_tokens: list[str], k1: float = 1.5, b: float = 0.75) -> dict[str, float]:
        q_counts = Counter(query_tokens)
        scores: dict[str, float] = {}
        doc_tfs = self.data["doc_tf"]
        doc_lens = self.data["doc_lens"]
        for did in self.docs:
            tf_map = doc_tfs[did]
            dl = doc_lens[did]
            s = 0.0
            for term, qf in q_counts.items():
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                idf = self.idf_word.get(term, 0.0)
                denom = tf + k1 * (1.0 - b + b * dl / self.avgdl)
                s += idf * (tf * (k1 + 1.0)) / denom * (1.0 + 0.1 * (qf - 1))
            scores[did] = s
        return scores

    def _rrf_fuse(
        self,
        rankings: list[tuple[dict[str, float], float]],
        k: int = 20,
    ) -> dict[str, float]:
        fused: dict[str, float] = {did: 0.0 for did in self.docs}
        for score_map, weight in rankings:
            positive = [(did, sc) for did, sc in score_map.items() if sc > 0.0]
            positive.sort(key=lambda kv: (-kv[1], kv[0]))
            for rank, (did, _) in enumerate(positive, start=1):
                fused[did] += weight / (k + rank)
        return fused

    def search(
        self,
        query_text: str,
        portal_module: str | None = None,
        top_k_tickets: int | None = None,
        top_k_notes: int | None = None,
        llm_client: GeminiClient | None = None,
    ) -> dict[str, Any]:
        """Run hybrid search and return ranked tickets, module notes, graph paths, and telemetry."""
        tk = top_k_tickets if top_k_tickets is not None else self.settings.top_k_tickets
        nk = top_k_notes if top_k_notes is not None else self.settings.top_k_notes

        error_codes = extract_error_codes(query_text)
        components = extract_technical_components(query_text)
        inferred_mod = infer_module(query_text, error_codes=error_codes, portal_module=portal_module)

        q_tokens = tokenize(query_text)
        bm25 = self._bm25_scores(q_tokens)
        q_word_vec = _tfidf_vector(Counter(q_tokens), self.idf_word)
        q_char_vec = _tfidf_vector(Counter(char_ngrams(query_text, 3, 4)), self.idf_char)

        tfidf_word = {did: _cosine_sparse(q_word_vec, vec) for did, vec in self._word_vecs.items()}
        tfidf_char = {did: _cosine_sparse(q_char_vec, vec) for did, vec in self._char_vecs.items()}

        # GraphRAG signal
        graph_res = query_knowledge_graph(self.graph, error_codes, components, inferred_mod)
        graph_scores: dict[str, float] = {}
        graph_scores.update(graph_res["ticket_scores"])
        graph_scores.update(graph_res["note_scores"])

        # Optional dense vector similarity via Gemini embeddings
        dense_scores: dict[str, float] = {}
        emb_tokens = 0
        emb_cost = 0.0
        used_dense = False
        if (
            self._dense_vecs
            and llm_client
            and llm_client.available
            and self.settings.enable_embeddings
            and self._dense_model == self.settings.gemini_embedding_model
        ):
            try:
                q_emb, emb_tokens, emb_cost = llm_client.embed_text(query_text)
                dense_scores = {
                    did: _cosine_dense(q_emb, vec)
                    for did, vec in self._dense_vecs.items()
                }
                used_dense = True
            except GeminiError:
                dense_scores = {}

        # Weighted Reciprocal Rank Fusion
        rankings: list[tuple[dict[str, float], float]] = [
            (bm25, 1.0),
            (tfidf_word, 0.9),
            (tfidf_char, 0.55),
            (graph_scores, 1.25),
        ]
        if used_dense:
            rankings.append((dense_scores, 1.35))

        fused = self._rrf_fuse(rankings, k=20)

        # Strong exact error-code tie-break/boost so exact known issues always rank at top
        for did, g_sc in graph_res["ticket_scores"].items():
            if g_sc >= 1.0:
                fused[did] += 0.08 * g_sc

        max_bm25 = max(bm25.values()) if bm25 else 0.0

        def _pack(did: str) -> dict[str, Any]:
            doc = self.docs[did]
            bm_norm = (bm25.get(did, 0.0) / max_bm25) if max_bm25 > 0 else 0.0
            # Calibrated 0..1 relevance signal for citations and confidence
            parts = [
                0.35 * min(1.0, bm_norm),
                0.30 * min(1.0, tfidf_word.get(did, 0.0) * 1.8),
                0.20 * min(1.0, tfidf_char.get(did, 0.0) * 2.0),
            ]
            if used_dense:
                parts.append(0.35 * max(0.0, dense_scores.get(did, 0.0)))
            if graph_scores.get(did, 0.0) >= 1.0:
                parts.append(0.45)
            elif graph_scores.get(did, 0.0) > 0:
                parts.append(0.15)
            rel = round(min(1.0, sum(parts)), 4)
            return {
                "doc": doc,
                "rrf_score": round(fused.get(did, 0.0), 5),
                "relevance": rel,
                "bm25": round(bm25.get(did, 0.0), 4),
                "tfidf_word": round(tfidf_word.get(did, 0.0), 4),
                "tfidf_char": round(tfidf_char.get(did, 0.0), 4),
                "dense": round(dense_scores.get(did, 0.0), 4) if used_dense else None,
                "graph": round(graph_scores.get(did, 0.0), 4),
            }

        ranked_tickets = sorted(
            (_pack(did) for did in self.ticket_ids),
            key=lambda x: (-x["rrf_score"], -x["relevance"], x["doc"]["id"]),
        )[:tk]

        ranked_notes = sorted(
            (_pack(did) for did in self.note_ids),
            key=lambda x: (-x["rrf_score"], -x["relevance"], x["doc"]["id"]),
        )[:nk]

        return {
            "tickets": ranked_tickets,
            "module_notes": ranked_notes,
            "inferred_module": inferred_mod,
            "error_codes": error_codes,
            "components": components,
            "graph_paths": graph_res["paths"],
            "graph_matched_roles": graph_res["matched_roles"],
            "used_dense": used_dense,
            "embedding_tokens": emb_tokens,
            "embedding_cost_usd": emb_cost,
        }
