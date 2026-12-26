import argparse
import sys
from pathlib import Path

from chunker import chunk
from config import CHUNK_OVERLAP, CHUNK_SIZE
from load import read_file


def problems_in(text: str) -> list[str]:
    # Chunk k problems dhoondta hai: bohat chhota, number ya symbols bht hn, line breaks bht hn agr to.
    found = []
    if len(text) < 120:
        found.append("very short")
    if sum(c.isalpha() for c in text) / max(len(text), 1) < 0.5:
        found.append("mostly digits or symbols")
    if text.count("\n") / max(len(text), 1) > 0.08:
        found.append("many line breaks (table or column mix?)")
    return found


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Check how a file is read and chunked")
    parser.add_argument("path", help="Path to a .pdf, .md or .txt file")
    parser.add_argument("--show", type=int, default=4, help="How many chunks to print in full")
    args = parser.parse_args()

    text = read_file(Path(args.path))
    chunks = chunk(text, CHUNK_SIZE, CHUNK_OVERLAP)
    flagged = [(i, problems_in(c)) for i, c in enumerate(chunks) if problems_in(c)]

    print(f"File: {args.path}")
    print(f"Pages marked: {text.count('--- page ')}, characters: {len(text)}")
    print(f"Chunks: {len(chunks)}, average length: {sum(map(len, chunks)) // max(len(chunks), 1)}")
    print(f"Flagged chunks: {len(flagged)}")
    for i, why in flagged[:15]:
        print(f"  #{i}: {', '.join(why)}")

    for i, c in enumerate(chunks[:args.show]):
        print(f"\n===== chunk #{i} ({len(c)} chars) =====\n{c}")


if __name__ == "__main__":
    main()
