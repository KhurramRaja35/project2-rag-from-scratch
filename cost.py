import json
import sys
import time

from ask import answer_question
from config import GROQ_INPUT_PRICE, GROQ_MODEL, GROQ_OUTPUT_PRICE, ROOT
from usage import USAGE, UsageTracker


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    golden = json.loads((ROOT / "golden.json").read_text(encoding="utf-8"))
    questions = [item["question"] for item in golden[:10]]   # pehle 10 sawal

    rows = []
    for question in questions:
        before = (USAGE.input_tokens, USAGE.output_tokens, USAGE.calls)
        answer = answer_question(question)
        used_in = USAGE.input_tokens - before[0]       # is sawal ke tokens
        used_out = USAGE.output_tokens - before[1]
        rows.append({"question": question, "in": used_in, "out": used_out,
                     "model_called": USAGE.calls > before[2], "found": answer.found})
        time.sleep(1)  # free tier ki rate limit se bachne ke liye

    n = len(rows)
    avg_in = sum(r["in"] for r in rows) / n
    avg_out = sum(r["out"] for r in rows) / n
    avg_cost = UsageTracker.cost_usd(avg_in, avg_out)

    lines = [
        "# Cost per answer", "",
        f"Model: {GROQ_MODEL}. Prices: ${GROQ_INPUT_PRICE} per 1M input tokens, "
        f"${GROQ_OUTPUT_PRICE} per 1M output tokens (paid-price equivalent; the free tier was used).",
        "Token counts come from the API usage data. Embeddings run locally and cost nothing.", "",
        "| Question | Input tokens | Output tokens | Cost (USD) |", "|---|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(f"| {r['question']} | {r['in']} | {r['out']} | "
                     f"{UsageTracker.cost_usd(r['in'], r['out']):.6f} |")
    lines += ["", f"**Average over {n} questions:** {avg_in:.0f} input tokens, {avg_out:.0f} output tokens, "
              f"**${avg_cost:.6f} per answer** (about ${avg_cost * 1000:.2f} per 1,000 answers).",
              f"Questions where the model was called: {sum(r['model_called'] for r in rows)} of {n}."]

    (ROOT / "cost_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
