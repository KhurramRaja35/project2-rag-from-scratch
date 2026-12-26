import json
import math
import re
from collections import Counter

import numpy as np

import config
from embedding import embed

MODES = ("vector", "bm25", "hybrid")


def tokenize(text: str) -> list[str]:
    # Lafzon mein todta hai (chhote huroof, sirf alphabets aur numbers).
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    """Keyword search (BM25), haath se likha hua. matching words check krta hai, matlab n."""

    def __init__(self, token_lists: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.lengths = [len(t) for t in token_lists]
        self.avg_len = sum(self.lengths) / max(len(token_lists), 1)
        self.tf = [Counter(t) for t in token_lists]        # har chunk mein lafz kitni baar repeat hyn
        self.df = Counter()                                 # lafz kitne chunks mein aaya
        for t in token_lists:
            self.df.update(set(t))
        self.n = len(token_lists)

    def idf(self, term: str) -> float:
        # Nadir lafz ka wazan zyada, aam lafz ka kam.
        n = self.df.get(term, 0)
        return math.log(1 + (self.n - n + 0.5) / (n + 0.5))

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        out = np.zeros(self.n)
        for i, tf in enumerate(self.tf):
            for term in set(query_tokens):
                freq = tf.get(term, 0)
                if freq:
                    norm = freq + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_len)
                    out[i] += self.idf(term) * freq * (self.k1 + 1) / norm
        return out


def _ranks(scores: np.ndarray) -> np.ndarray:
    # Har chunk ka rank (1 = sab se behtar).
    order = np.argsort(-scores)
    ranks = np.empty(len(scores), dtype=int)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks


class SearchIndex:
    """Chunks, unke vectors aur BM25 ek jagah. search() teen tareeqon se dhoondta hai."""

    def __init__(self, records: list[dict], vectors: np.ndarray):
        if len(records) != len(vectors):
            raise RuntimeError("Index is corrupted: rebuild it with `uv run index.py`.")
        self.records = records
        self.vectors = vectors
        self.bm25 = BM25([tokenize(r["text"]) for r in records])

    def search(self, question: str, k: int = config.TOP_K, mode: str | None = None) -> list[dict]:
        mode = mode or config.RETRIEVER
        if mode not in MODES:
            raise ValueError(f"Unknown retriever '{mode}'. Use one of: {', '.join(MODES)}")

        cosine = self.vectors @ embed([question])[0]   # vectors normalized hain: dot = cosine
        if mode == "vector":
            order = np.argsort(-cosine)[:k]
        elif mode == "bm25":
            order = np.argsort(-self.bm25.scores(tokenize(question)))[:k]
        else:
            # Hybrid: dono ranks ko Reciprocal Rank Fusion se jorte hain.
            keyword = self.bm25.scores(tokenize(question))
            fused = 1.0 / (config.RRF_K + _ranks(cosine))
            matched = keyword > 0                       # keyword match na ho to us ka vote nahi
            fused[matched] += 1.0 / (config.RRF_K + _ranks(keyword)[matched])
            order = np.argsort(-fused)[:k]

        # "score" hamesha cosine hota hai, kyunke refusal ka faisla isi se hota hai.
        return [self.records[i] | {"score": float(cosine[i])} for i in order]


_cache = {}


def load_index(index_dir=None) -> SearchIndex:
    # Index ek hi baar disk se parha jata hai.
    index_dir = index_dir or config.INDEX_DIR
    key = str(index_dir)
    if key not in _cache:
        vectors = np.load(index_dir / "vectors.npy")
        records = json.loads((index_dir / "chunks.json").read_text(encoding="utf-8"))
        _cache[key] = SearchIndex(records, vectors)
    return _cache[key]


def retrieve(question: str, k: int = config.TOP_K, mode: str | None = None, index_dir=None) -> list[dict]:
    """Sawal ke sab se milte julte k chunks wapas deta hai (score ke saath)."""
    return load_index(index_dir).search(question, k, mode)
