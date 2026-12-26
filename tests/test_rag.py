import hashlib
import re

import numpy as np
import pytest

import ask
import config
import evaluate
import index
import retrieve
from chunker import chunk
from generate import ModelAnswer
from load import clean_pages, tidy_text
from retrieve import BM25, SearchIndex, tokenize


def fake_embed(texts):
    # Asli model ki jagah: lafzon ko 128 khanon mein hash karta hai (sirf tests ke liye).
    out = np.zeros((len(texts), 128), dtype="float32")
    for row, text in enumerate(texts):
        for word in re.findall(r"[a-z]+", text.lower()):
            out[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % 128] += 1
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(norms == 0, 1, norms)


DOCS = [
    {"source": "refunds.md", "text": "Refunds are issued within fourteen days of purchase. Contact support to start a refund."},
    {"source": "shipping.md", "text": "We ship to all cities in Pakistan within three days by courier."},
    {"source": "office.md", "text": "Our office is closed on Sundays and public holidays."},
]


@pytest.fixture
def search_index(monkeypatch):
    monkeypatch.setattr(retrieve, "embed", fake_embed)
    records = index.make_records(DOCS, 800, 150)
    return SearchIndex(records, fake_embed([r["text"] for r in records]))


# ---------- chunker ----------
def test_chunk_overlap_and_no_duplicate_tail():
    assert all(len(c) <= 800 for c in chunk("a" * 2000, 800, 150))
    assert len(chunk("b" * 800, 800, 150)) == 1


def test_chunk_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk("hello", size=100, overlap=100)


def test_chunk_overlap_content():
    text = "".join(chr(97 + i % 26) for i in range(1500))
    first, second = chunk(text, 800, 150)[:2]
    assert first[-150:] == second[:150]


# ---------- loading and cleaning ----------
def test_clean_pages_removes_footers_and_icon_glyphs():
    names = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta"]
    pages = [f"Topic {w} explained here.\nDeck footer {n:02d} / 14\nNote\ue092 text" for n, w in enumerate(names, 1)]
    cleaned = clean_pages(pages)
    assert all("Deck footer" not in p for p in cleaned)
    assert all("\ue092" not in p for p in cleaned)
    assert "Topic gamma explained here." in cleaned[2]


def test_tidy_text_joins_hyphenated_words_and_collapses_space():
    assert tidy_text("informa-\ntion   is\n\n\n\nkey") == "information is\n\nkey"
    assert tidy_text("state-of-the-art stays") == "state-of-the-art stays"


# ---------- retrievers ----------
def test_tokenize_and_bm25_prefers_exact_keywords():
    docs = [tokenize("refund policy within fourteen days"), tokenize("shipping to all cities")]
    scores = BM25(docs).scores(tokenize("refund"))
    assert scores[0] > 0 and scores[1] == 0


@pytest.mark.parametrize("mode", ["vector", "bm25", "hybrid"])
def test_every_mode_finds_the_right_document(search_index, mode):
    hits = search_index.search("refunds are issued within fourteen days", k=2, mode=mode)
    assert hits[0]["source"] == "refunds.md"
    assert len(hits) == 2


def test_unknown_mode_is_rejected(search_index):
    with pytest.raises(ValueError):
        search_index.search("anything", mode="magic")


def test_hybrid_returns_cosine_as_score(search_index):
    hit = search_index.search("shipping cities", k=1, mode="hybrid")[0]
    assert 0 <= hit["score"] <= 1.0001


# ---------- index ----------
def test_index_rebuilds_when_documents_change(tmp_path, monkeypatch):
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text("Alpha document text about refunds. " * 5, encoding="utf-8")
    monkeypatch.setattr(index, "embed", fake_embed)
    idx = tmp_path / "idx"
    index.build_index(docs, idx)
    assert index.index_is_current(docs, idx)
    (docs / "a.md").write_text("Completely different words.", encoding="utf-8")
    assert not index.index_is_current(docs, idx)


# ---------- evaluation ----------
def test_first_hit_rank_ignores_case_and_line_breaks():
    hits = [{"text": "nothing"}, {"text": "The pass\nmark is 60%"}]
    assert evaluate.first_hit_rank(hits, "Pass Mark is 60%") == 2
    assert evaluate.first_hit_rank(hits, "missing phrase") is None


def test_check_golden_reports_bad_entries():
    docs = [{"source": "a.pdf", "text": "The pass mark is 60 percent"}]
    golden = [{"question": "q", "expected_source": "a.pdf", "expected_phrase": "pass mark is 60"},
              {"question": "q2", "expected_source": "a.pdf", "expected_phrase": "not there"},
              {"question": "q3", "expected_source": "b.pdf", "expected_phrase": "x"}]
    problems = evaluate.check_golden(docs, golden)
    assert any("not there" in p for p in problems)
    assert any("b.pdf" in p for p in problems)
    assert any("has 3 questions" in p for p in problems)


def test_evaluate_config_counts_recall(monkeypatch):
    monkeypatch.setattr(evaluate, "embed", fake_embed)
    monkeypatch.setattr(retrieve, "embed", fake_embed)
    golden = [{"question": "how long do refunds take", "expected_source": "refunds.md", "expected_phrase": "fourteen days"},
              {"question": "when is the office closed", "expected_source": "office.md", "expected_phrase": "closed on Sundays"},
              {"question": "what is the capital of Mars", "expected_source": "office.md", "expected_phrase": "olympus mons"}]
    rows = evaluate.evaluate_config(DOCS, 800, 150, golden)
    assert {r["mode"] for r in rows} == {"vector", "bm25", "hybrid"}
    for row in rows:
        assert row["counts"][5] == 2 and row["total"] == 3
        assert row["misses"] == ["what is the capital of Mars"]


def test_golden_json_is_valid():
    golden = evaluate.load_golden()
    assert len(golden) == 20
    assert len({g["question"] for g in golden}) == 20


# ---------- ask flow ----------
def hits(score=0.8):
    return [{"id": "a.md#0", "source": "a.md", "text": "Refunds take 14 days.", "score": score}]


def test_low_scores_refuse_without_calling_the_model(monkeypatch):
    monkeypatch.setattr(ask, "ensure_index", lambda: None)
    monkeypatch.setattr(ask, "retrieve", lambda q: hits(0.05))
    monkeypatch.setattr(ask, "generate", lambda *a: pytest.fail("model must not be called"))
    result = ask.answer_question("who won the match?")
    assert not result.found and result.citations == []


def test_gate_uses_best_score_among_hits_not_first(monkeypatch):
    # Hybrid mein pehla hit kam cosine ka ho sakta hai, magar doosra qareeb ho.
    monkeypatch.setattr(ask, "ensure_index", lambda: None)
    monkeypatch.setattr(ask, "retrieve", lambda q: [{**hits(0.1)[0], "id": "a.md#1"}, hits(0.7)[0]])
    monkeypatch.setattr(ask, "generate", lambda *a: ModelAnswer(answer="14 days", chunk_ids=["a.md#0"], found=True))
    assert ask.answer_question("how long?").found


def test_valid_answer_gets_citations_with_source(monkeypatch):
    monkeypatch.setattr(ask, "ensure_index", lambda: None)
    monkeypatch.setattr(ask, "retrieve", lambda q: hits())
    monkeypatch.setattr(ask, "generate", lambda *a: ModelAnswer(answer="14 days", chunk_ids=["a.md#0", "a.md#0"], found=True))
    result = ask.answer_question("how long?")
    assert result.found and len(result.citations) == 1
    assert result.citations[0].source == "a.md" and result.citations[0].chunk_id == "a.md#0"


def test_invented_chunk_ids_cause_refusal(monkeypatch):
    monkeypatch.setattr(ask, "ensure_index", lambda: None)
    monkeypatch.setattr(ask, "retrieve", lambda q: hits())
    monkeypatch.setattr(ask, "generate", lambda *a: ModelAnswer(answer="made up", chunk_ids=["zzz.md#9"], found=True))
    assert not ask.answer_question("how long?").found


def test_model_saying_not_found_is_a_refusal(monkeypatch):
    monkeypatch.setattr(ask, "ensure_index", lambda: None)
    monkeypatch.setattr(ask, "retrieve", lambda q: hits())
    monkeypatch.setattr(ask, "generate", lambda *a: ModelAnswer(answer="I don't know", chunk_ids=[], found=False))
    result = ask.answer_question("unrelated")
    assert not result.found and result.answer == ask.REFUSAL


def test_cost_formula():
    from usage import UsageTracker
    assert round(UsageTracker.cost_usd(1_000_000, 1_000_000), 6) == round(config.GROQ_INPUT_PRICE + config.GROQ_OUTPUT_PRICE, 6)
