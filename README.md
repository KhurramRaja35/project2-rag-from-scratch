# RAG from Scratch: ask questions over my course documents

**Demo video (2 minutes): [PASTE VIDEO LINK HERE]**

## The problem

Course material is spread over many slide decks and briefs, so finding one rule (a grade
weight, a late work policy, a setup command) means opening PDFs one by one. This system
answers questions over 16 documents in plain English, **cites the exact chunk** behind every
answer, and **says "I don't know"** when the documents don't cover the question. It is built by
hand with no RAG framework: my own loader, chunker, keyword and vector retrievers, and answer step.

| Headline numbers | |
|---|---|
| Recall@5 on 20 golden questions (hybrid, 800/150) | 17/20 (85%) |
| Recall@5 with vector search alone | 13/20 (65%) |
| Cost per answer | $0.000113 (about $0.11 per 1,000 answers) |
| Documents and chunks | 16 documents, 198 chunks |
| Tests | 22 passing |

## Example answers

A question answered from the messy public PDF:

    $ uv run ask.py "What BLEU score does the Transformer reach on the English-to-German translation task?"
    {
      "answer": "The Transformer reaches a BLEU score of 28.4 on the English-to-German translation task.",
      "citations": [
        { "source": "public_doc.pdf", "chunk_id": "public_doc.pdf#35" },
        { "source": "public_doc.pdf", "chunk_id": "public_doc.pdf#1" }
      ],
      "found": true
    }

A question from the course outline:

    $ uv run ask.py "What is the pass mark for the course?"
    {
      "answer": "The pass mark for the course is 60%.",
      "citations": [
        { "source": "IEC_Agentic_AI_Developer_Course_Outline_New.pdf",
          "chunk_id": "IEC_Agentic_AI_Developer_Course_Outline_New.pdf#25" }
      ],
      "found": true
    }

A refusal, because the documents never state a price:

    $ uv run ask.py "How much does the course cost?"
    {
      "answer": "I don't know. That isn't in the documents.",
      "citations": [],
      "found": false
    }

## Results

I wrote 20 golden questions (`golden.json`). Each has an expected phrase. A question is a **hit
at k** when one of the top k retrieved chunks contains that phrase (case-insensitive, whitespace
normalised). `uv run evaluate.py` runs every retriever at two chunk sizes, and **every run is
appended to `results.md`**. All 12 rows are below.

| Run | Chunk size/overlap | Retriever | Recall@3 | Recall@5 | Recall@10 |
|---|---|---|---|---|---|
| baseline | 800/150 (198 chunks) | vector | 11/20 | 14/20 (70%) | 18/20 |
| baseline | 800/150 (198 chunks) | bm25 | 15/20 | 17/20 (85%) | 19/20 |
| baseline | 800/150 (198 chunks) | hybrid | 15/20 | 17/20 (85%) | 17/20 |
| baseline | 400/80 (403 chunks) | vector | 14/20 | 15/20 (75%) | 15/20 |
| baseline | 400/80 (403 chunks) | bm25 | 16/20 | 17/20 (85%) | 19/20 |
| baseline | 400/80 (403 chunks) | hybrid | 14/20 | 17/20 (85%) | 18/20 |
| final | 800/150 (198 chunks) | vector | 9/20 | 13/20 (65%) | 18/20 |
| final | 800/150 (198 chunks) | bm25 | 14/20 | 17/20 (85%) | 19/20 |
| final | 800/150 (198 chunks) | hybrid | 14/20 | 17/20 (85%) | 17/20 |
| final | 400/80 (403 chunks) | vector | 12/20 | 14/20 (70%) | 15/20 |
| final | 400/80 (403 chunks) | bm25 | 15/20 | 17/20 (85%) | 19/20 |
| final | 400/80 (403 chunks) | hybrid | 13/20 | 17/20 (85%) | 18/20 |

The baseline used the first version of the golden set. Before the final run I replaced two
questions that never missed (contact hours, completion certificate) with two questions about the
messy paper (BLEU score, training time), so the two runs differ by two questions and are not
strictly comparable. With only 20 questions, one question is 5 percentage points, so small
differences are noise.

### What I chose and why

I kept **chunk size 800 with overlap 150, hybrid retrieval and k = 5**.

- **Retriever:** BM25 and hybrid tie at 17/20 (85%) at recall@5 in both runs, and both beat vector
  search alone (65% to 70%). Vector search misses questions that hinge on exact terms or numbers.
  My golden questions reuse the documents' own words, which favours keyword search, so the table
  alone cannot separate BM25 from hybrid, and BM25 is never worse in it (19/20 against 17/20 at
  k = 10). I chose hybrid for a design reason, not a measured one: the refusal gate reads cosine
  scores, and hybrid keeps vector candidates in the top 5, while BM25 alone can return chunks
  that match keywords but have low cosine scores. Hybrid also handles paraphrased questions
  better in principle, but my golden set does not test that.
- **Chunk size:** 400/80 gave no gain at recall@5 (still 17/20 for BM25 and hybrid) and doubled
  the chunk count (403 against 198), so 800/150 is cheaper to index and search.
- **k = 5:** hybrid goes from 14/20 at k = 3 to 17/20 at k = 5. Going to k = 10 added nothing for
  hybrid (17/20), while BM25 reached 19/20, so I kept five chunks to keep the prompt small
  (about 1,100 input tokens per answer).

### Where it still fails

- "What does an AI agent consist of?" and "What does a 429 error mean?" miss in all six
  configurations. Likely cause (not verified): the answer is a very short slide line, and the word
  "agent" appears in nearly every chunk of this course.
- "How many attempts does the retry loop in Assignment 2 allow?" misses with hybrid at 800/150.
- Vector search alone misses 7 of 20 questions at 800/150 in the final run, including the BLEU
  question and "What are the two halves of a RAG pipeline?".
- **Gate false refusal:** "Which temperature setting gives repeatable answers?" is counted as a
  retrieval hit by the evaluation, but its best cosine score was 0.27, below the 0.30 gate, so it
  was refused before the model ran. A chunk of 800 characters that mixes several slides gets a
  low cosine score even when it contains the answer.

## Cost per answer

`uv run cost.py` runs the first 10 golden questions and writes `cost_results.md`. Token counts
come from the API usage data. Embeddings run locally and cost nothing.

| Average input tokens | Average output tokens | Cost per answer |
|---|---|---|
| 1,116 | 97 | $0.000113 |

- Model `openai/gpt-oss-20b` on Groq, priced at $0.075 per 1M input and $0.30 per 1M output
  tokens. I used the free tier, so this is the paid-price equivalent.
- The model was called for 9 of 10 questions. The tenth was refused by the score gate and used
  no tokens. Over the 9 answered questions the average is about 1,239 input tokens, 108 output
  tokens and $0.000125.

## How it works

```mermaid
flowchart TD
    A["Documents: PDF, text, markdown"] --> B["Load and clean pages"]
    B --> C["Chunk with overlap"]
    C --> D["Embed once, save vectors"]
    Q["Question"] --> E["Retrieve top 5: vector, BM25 or hybrid"]
    D --> E
    E --> F{"Best cosine score at least 0.30?"}
    F -- "no" --> R["I don't know"]
    F -- "yes" --> G["Groq answers from those chunks only"]
    G --> H{"Valid cited chunk ids and found?"}
    H -- "no" --> R
    H -- "yes" --> I["Answer with citations"]
```

- **Index time (once):** load files, remove icon glyphs and headers or footers that repeat on most
  pages, join hyphenated line ends, collapse whitespace, mark pages with `--- page N ---`, cut
  into chunks, embed with `all-MiniLM-L6-v2`, and save to `index/`.
- **Query time:** embed the question, retrieve five chunks, answer from only those chunks, and
  return structured JSON: `answer`, `citations` (source file and chunk id) and `found`.
- **Retrievers (all written by hand):** vector search by cosine similarity, BM25 keyword search,
  and hybrid, which merges the two rankings with reciprocal rank fusion (constant 60).
- **Three refusal nets:** a score gate before the model is called, a check that every cited chunk
  id was really retrieved (the source file name comes from my own index, so the model cannot
  invent one), and the model's own "not found" flag.

## Messy documents

I added the public paper "Attention Is All You Need" (Vaswani et al., arXiv 1706.03762) as
`public_doc.pdf`. It has two columns, an author block, footnotes, equations and a reference list.

`uv run inspect_chunks.py docs\public_doc.pdf` showed 15 pages, 39,771 characters and 61 chunks.
Six chunks were flagged: chunks 33 and 38 are mostly digits or symbols (equations and tables), and
chunks 57 to 60 have many line breaks (the reference list). Chunk 0 is cluttered with the
permission notice and the author block.

What I changed in `load.py` because of this: join words hyphenated at a line end, collapse repeated
spaces and blank lines, and remove headers and footers that repeat on most pages. What is still
wrong: the hyphen fix joined "English-to-German" into "Englishto-German" at a line break, equation
chunks read as noise, and column order is not always preserved. The BLEU question was still
answered correctly with a citation, and 61 chunks of this one file also add noise for other questions.
The tool reads text PDFs only: scanned pages have no text and are skipped with a warning (no OCR).

## Decisions

| Decision | Choice | Why |
|---|---|---|
| Chunk size and overlap | 800 / 150 | Same recall as 400/80 at k = 5, half the chunks |
| Retriever | Hybrid (BM25 plus vectors, reciprocal rank fusion) | Ties BM25 at recall@5, beats vector search, keeps cosine candidates for the refusal gate |
| k | 5 | Recall rises from 14/20 to 17/20 between k = 3 and k = 5, and the prompt stays small |
| Embeddings | all-MiniLM-L6-v2, local | Free, no key, fast on a laptop. Documents and questions use the same model |
| Refusal threshold | 0.30 cosine | Blocks clearly unrelated questions. Near-topic ones (like course cost) are caught by the model's own check |
| Answer model | Groq `openai/gpt-oss-20b`, strict JSON schema | Free tier, structured output, `temperature` 0 for repeatable answers |
| Evaluation | Expected phrase in a top-k chunk | Checks retrieval without a judge model, and anyone can rerun it |
| Framework | None | The brief asks for my own chunker and retriever |

## Documents

16 documents in `docs/`, which become 198 chunks:

| File | What it is |
|---|---|
| Assignment_01_Two_Provider_Cost_Tracker.pdf | Assignment 1 brief |
| Assignment_02_Messy_Text_to_JSON.pdf | Assignment 2 brief |
| Assignment_03_One_Idea_Three_Posts.pdf | Assignment 3 brief |
| Assignment_05_RAG_v0.pdf | Assignment 5 brief |
| IEC_Agentic_AI_Developer_Course_Outline_New.pdf | Course outline: schedule, grading, projects |
| Project_01_AI_Social_Media_Agent.pdf | Project 1 brief |
| public_doc.pdf | "Attention Is All You Need" (public paper, the messy file) |
| w1_s1_how_llms_work.pdf | Week 1, Session 1 slides |
| w1_s2_dev_setup_lab.pdf | Week 1, Session 2 slides |
| w2_s1_context_engineering.pdf | Week 2, Session 1 slides |
| w2_s2_apis_json_lab.pdf | Week 2, Session 2 slides |
| w3_s1_coding_agents.pdf | Week 3, Session 1 slides |
| w3_s2_workflows_tools_n8n.pdf | Week 3, Session 2 slides |
| w4_s1_images_voice_approvals.pdf | Week 4, Session 1 slides |
| w5_s1_embeddings.pdf | Week 5, Session 1 slides |
| w5_s2_rag_no_framework.pdf | Week 5, Session 2 slides |

All except `public_doc.pdf` are the instructor's course materials, so this repository is
**private** and the TA has access. The paper is public and is credited to its authors.

## Limitations

- The golden set tests retrieval only, not answer quality. I checked answers by hand on a sample,
  and found one bad one: for "What are the eligibility criteria for getting the certification?" the
  system added a condition that was an instruction to the instructor ("certifications must remain
  free before Week 1") and left out the requirement to submit all five projects.
- The 0.30 gate refused one valid question (see "Where it still fails"). Lowering it would let more
  unrelated questions reach the model, which would then have to refuse them on its own.
- Fixed-size chunks can cut a sentence in half, and one chunk can mix two slides.
- Diagrams and images are not read, and scanned PDFs are skipped (no OCR).
- The golden questions share words with the documents, which favours keyword search.
- 20 golden questions are few: results differ by one question in 5 percentage points.

## Setup and run

1. Install [uv](https://docs.astral.sh/uv/). The project pins Python 3.12 in `.python-version`
   (PyTorch does not support newer versions yet).
2. Clone the repo and install:

       git clone https://github.com/KhurramRaja35/project2-rag-from-scratch.git
       cd project2-rag-from-scratch
       uv sync

3. Copy `.env.example` to `.env` and set `GROQ_API_KEY` (free from console.groq.com).
4. Ask a question. The first run downloads the embedding model (about 90 MB). The index is
   committed, and it is rebuilt automatically if a document changes.

       uv run ask.py "What is the pass mark for the course?"

Output is JSON on standard output: `answer`, `citations` (each with `source` and `chunk_id`) and
`found`. Other commands:

    uv run ask.py "question" --hits-only         # show retrieved chunks and scores
    uv run ask.py "question" --retriever vector  # override the retriever
    uv run evaluate.py --label "my run"          # recall@3/5/10, appends to results.md
    uv run evaluate.py --check-golden            # check every expected phrase exists
    uv run cost.py                               # cost per answer over 10 questions
    uv run inspect_chunks.py docs\public_doc.pdf # see how a file is chunked
    uv run pytest                                # 22 tests

## Project structure

    ask.py             entry point: question in, JSON out
    config.py          paths, chunk size, retriever, prices
    load.py            read and clean text, md and pdf files
    chunker.py         fixed size chunks with overlap
    embedding.py       sentence-transformers wrapper
    index.py           build, save and check the index
    retrieve.py        vector, BM25 and hybrid search
    generate.py        prompt, Groq call, structured answer
    evaluate.py        recall@k on golden.json
    golden.json        20 questions with expected phrases
    results.md         every evaluation run
    cost.py            cost per answer
    cost_results.md    per-question cost table
    inspect_chunks.py  chunk checker for messy files
    tests/             pytest tests
    docs/  index/      documents and saved vectors

## Security

`.env` is never committed. The Groq key is read from the environment only.