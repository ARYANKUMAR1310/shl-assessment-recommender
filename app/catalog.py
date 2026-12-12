import json
import re
from pathlib import Path
from typing import Any
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

KEY_TO_CODE = {
    "Ability & Aptitude": "A",
    "Biodata & Situational Judgment": "B",
    "Competencies": "C",
    "Development & 360": "D",
    "Assessment Exercises": "E",
    "Knowledge & Skills": "K",
    "Personality & Behavior": "P",
    "Simulations": "S",
}

DOMAIN_STOPWORDS = {
    "hire", "hiring", "recruit", "recruiting", "recruiter", "looking",
    "need", "want", "find", "recommend", "recommendation", "assessments",
    "assessment", "test", "tests", "testing", "solution", "solutions",
    "candidate", "candidates", "role", "position", "job", "someone",
    "person", "people", "team", "work", "works", "working", "mid", "level",
    "senior", "junior", "years", "experience", "shl", "catalog",
}


def clean_query(text: str) -> str:
    tokens = re.findall(r"[a-zA-Z0-9+#.-]+", text.lower())
    filtered = [t for t in tokens if t not in DOMAIN_STOPWORDS and len(t) > 1]
    return " ".join(filtered) if filtered else text


def keys_to_test_type(keys: list[str]) -> str:
    codes = sorted({KEY_TO_CODE[k] for k in keys if k in KEY_TO_CODE})
    return ", ".join(codes) if codes else "K"


class SHLCatalog:
    def __init__(self, catalog_path: str = "data/shl_product_catalog.json"):
        raw_items = json.loads(Path(catalog_path).read_text(encoding="utf-8"))
        self.items: list[dict[str, Any]] = []
        self.by_id: dict[int, dict[str, Any]] = {}
        self.by_url: dict[str, dict[str, Any]] = {}

        corpus: list[str] = []
        for idx, item in enumerate(raw_items):
            name = (item.get("name") or "").strip()
            url = (item.get("link") or item.get("url") or "").strip()
            keys = item.get("keys") or []
            job_levels = item.get("job_levels") or []
            description = (item.get("description") or "").strip()
            duration = (item.get("duration") or item.get("duration_raw") or "").strip()
            languages = item.get("languages") or []
            test_type = keys_to_test_type(keys)

            record = {
                "id": idx,
                "name": name,
                "url": url,
                "test_type": test_type,
                "keys": keys,
                "job_levels": job_levels,
                "duration": duration,
                "languages": languages,
                "description": description,
            }
            self.items.append(record)
            self.by_id[idx] = record
            if url:
                self.by_url[url] = record

            doc = (
                f"{name} {name} {name} "
                f"{' '.join(keys)} {' '.join(job_levels)} "
                f"{description}"
            )
            corpus.append(doc)

        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)

    def _score_single_query(
        self,
        query: str,
        preferred_types: list[str] | None = None,
        preferred_levels: list[str] | None = None,
    ) -> np.ndarray:
        cleaned = clean_query(query)
        q_vec = self.vectorizer.transform([cleaned])
        scores = cosine_similarity(q_vec, self.tfidf_matrix).flatten()

        q_tokens = set(re.findall(r"[a-z0-9]+", cleaned.lower()))
        pref_types = {t.strip().upper() for t in (preferred_types or []) if t.strip()}
        pref_levels = {lvl.strip().lower() for lvl in (preferred_levels or []) if lvl.strip()}

        boosted = np.copy(scores)
        for idx, item in enumerate(self.items):
            name_lower = item["name"].lower()
            name_tokens = set(re.findall(r"[a-z0-9]+", name_lower))
            overlap = len(q_tokens & name_tokens)
            if overlap:
                boosted[idx] += 0.14 * overlap

            for tok in q_tokens:
                if len(tok) >= 3 and tok in name_lower:
                    boosted[idx] += 0.25

            if pref_types:
                item_codes = {c.strip() for c in item["test_type"].split(",")}
                if item_codes & pref_types:
                    boosted[idx] += 0.12

            if pref_levels:
                item_levels = {lvl.lower() for lvl in item["job_levels"]}
                if item_levels & pref_levels:
                    boosted[idx] += 0.08

        return boosted

    def search_multi(
        self,
        queries: list[str],
        top_k: int = 24,
        preferred_types: list[str] | None = None,
        preferred_levels: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        valid_queries = [q.strip() for q in queries if q and q.strip()]
        if not valid_queries:
            return self.items[:top_k]

        ranked_lists: list[list[int]] = []
        for q in valid_queries:
            scores = self._score_single_query(q, preferred_types, preferred_levels)
            ranked_lists.append([int(i) for i in np.argsort(scores)[::-1][:top_k]])

        # Round-robin interleave so multi-facet queries (e.g. Java + stakeholder personality) share top 5 slots
        merged: list[dict[str, Any]] = []
        seen: set[int] = set()
        for rank_pos in range(top_k):
            for rlist in ranked_lists:
                if rank_pos < len(rlist):
                    item_id = rlist[rank_pos]
                    if item_id not in seen:
                        seen.add(item_id)
                        merged.append(self.by_id[item_id])
                        if len(merged) >= top_k:
                            return merged
        return merged

    def find_mentioned_items(self, text: str, limit: int = 8) -> list[dict[str, Any]]:
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
        tl = text.lower()
        stop = set(ENGLISH_STOP_WORDS) | DOMAIN_STOPWORDS
        toks = {t for t in re.findall(r'[a-z0-9]+', tl) if len(t) >= 3 and t not in stop}
        if not toks:
            return []
        scored = []
        for item in self.items:
            nl = item['name'].lower()
            dl = item['description'].lower()
            nw = set(re.findall(r'[a-z0-9]+', nl))
            sc = 45 if nl in tl else 0
            for t in toks:
                if t == 'opq' and 'opq32r' in nw:
                    sc += 40
                elif t in nw:
                    sc += 25
                elif f'({t})' in dl:
                    sc += 35
                elif any(w.startswith(t) for w in nw):
                    sc += 15
            if sc > 0:
                if 'report' not in toks and 'report' in nw:
                    sc -= 15
                if 'profile' not in toks and 'profile' in nw:
                    sc -= 12
                sc -= len(nw - toks)
                scored.append((sc, item))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [it for _, it in scored[:limit]]

catalog = SHLCatalog()
