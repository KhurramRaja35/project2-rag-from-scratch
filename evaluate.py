import argparse
import json
import sys
from datetime import datetime

from config import CHUNK_OVERLAP, CHUNK_SIZE, ROOT
from embedding import embed
from index import make_records
from load import load_documents
from retrieve import MODES, SearchIndex

GOLDEN_FILE = ROOT / "golden.json"
RESULTS_FILE = ROOT / "results.md"
DEFAULT_CONFIGS = [(800, 150), (400, 80)]   # (chunk size, overlap)
KS = (3, 5, 10)                             # recall at 3, 5 aur 10


def normalize(text: str) -> str:
    # Chhote huroof aur ek jaisi spaces, taake line breaks se phrase na tootay.
    return " ".join(text.lower().split())


def load_golden() -> list[dict]:
    golden = json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))
    for n, item in enumerate(golden, start=1):
        for key in ("question", "expected_source", "expected_phrase"):
            if not item.get(key):
                raise ValueError(f"golden.json item {n} is missing '{key}'")
    return golden


def check_golden(docs: list[dict], golden: list[dict]) -> list[str]:
    """Har expected_phrase ko uske expected_source ke text mein dhoondta hai. Masail ki list wapas."""
    texts = {d["source"]: normalize(d["text"]) for d in docs}
    problems = []
    if len(golden) != 20:
        problems.append(f"golden.json has {len(golden)} questions; the brief asks for 20.")
    for n, item in enumerate(golden, start=1):
        text = texts.get(item["expected_source"])
        if text is None:
            problems.append(f"#{n}: file '{item['expected_source']}' is not in docs/")
        elif normalize(item["expected_phrase"]) not in text:
            problems.append(f"#{n}: phrase not found in {item['expected_source']}: "
                            f"'{item['expected_phrase']}'")
    return problems


def first_hit_rank(hits: list[dict], phrase: str) -> int | None:
    """Pehle chunk ka rank (1 se shuru) jis mein phrase hai. Na mile to None."""
    needle = normalize(phrase)
    for rank, hit in enumerate(hits, start=1):
        if needle in normalize(hit["text"]):
            return rank
    return None


def evaluate_config(docs, size, overlap, golden):
    """Ek chunk size ke liye teeno retrievers ko 20 sawalon par chalata hai."""
    records = make_records(docs, size, overlap)
    index = SearchIndex(records, embed([r["text"] for r in records]))
    rows = []
    for mode in MODES:
        counts = {k: 0 for k in KS}
        misses = []
        for item in golden:
            hits = index.search(item["question"], k=max(KS), mode=mode)
            rank = first_hit_rank(hits, item["expected_phrase"])
            for k in KS:
                if rank is not None and rank <= k:
                    counts[k] += 1
            if rank is None or rank > 5:
                misses.append(item["question"])
        rows.append({"size": size, "overlap": overlap, "chunks": len(records),
                     "mode": mode, "counts": counts, "misses": misses, "total": len(golden)})
    return rows


def format_row(label: str, date: str, row: dict) -> str:
    n = row["total"]
    r5 = row["counts"][5]
    return (f"| {label} | {date} | {row['size']}/{row['overlap']} ({row['chunks']} chunks) | "
            f"{row['mode']} | {row['counts'][3]}/{n} | {r5}/{n} ({r5 / n * 100:.0f}%) | "
            f"{row['counts'][10]}/{n} |")


HEADER = ("| Run | Date | Chunk size/overlap | Retriever | Recall@3 | Recall@5 | Recall@10 |\n"
          "|---|---|---|---|---|---|---|\n")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Recall@k evaluation on golden.json")
    parser.add_argument("--label", default="run", help="Name of this run, e.g. 'baseline'")
    parser.add_argument("--check-golden", action="store_true",
                        help="Only check that every expected phrase exists in its file")
    parser.add_argument("--configs", help="Chunk configs, e.g. 800:150,400:80")
    parser.add_argument("--no-save", action="store_true", help="Do not append to results.md")
    args = parser.parse_args()

    docs = load_documents()
    golden = load_golden()

    if args.check_golden:
        problems = check_golden(docs, golden)
        print("\n".join(problems) if problems else f"OK: all {len(golden)} golden items check out.")
        sys.exit(1 if problems else 0)

    configs = DEFAULT_CONFIGS
    if args.configs:
        configs = [tuple(int(x) for x in part.split(":")) for part in args.configs.split(",")]

    date = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = []
    for size, overlap in configs:
        print(f"Evaluating chunk size {size}, overlap {overlap}...", file=sys.stderr)
        for row in evaluate_config(docs, size, overlap, golden):
            lines.append(format_row(args.label, date, row))
            if row["misses"]:
                print(f"\nMISSES at 5 ({row['mode']}, {size}/{overlap}):")
                for question in row["misses"]:
                    print(f"  - {question}")

    print("\n" + HEADER + "\n".join(lines))
    if not args.no_save:
        new_file = not RESULTS_FILE.exists()
        with RESULTS_FILE.open("a", encoding="utf-8") as file:
            if new_file:
                file.write("# Results\n\nEvery evaluation run is appended below.\n\n" + HEADER)
            file.write("\n".join(lines) + "\n")
        print(f"\nAppended {len(lines)} rows to {RESULTS_FILE.name}", file=sys.stderr)


if __name__ == "__main__":
    main()
