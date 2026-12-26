from config import GROQ_INPUT_PRICE, GROQ_OUTPUT_PRICE


class UsageTracker:
    """Har Groq call ke tokens yahan jama hote hain, taake cost per answer nikal sake."""

    def __init__(self) -> None:
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    def add(self, usage) -> None:
        # usage woh object hai jo API response mein aata hai (estimate nahi, asli ginti).
        if usage is None:
            return
        self.calls += 1
        self.input_tokens += getattr(usage, "prompt_tokens", 0) or 0
        self.output_tokens += getattr(usage, "completion_tokens", 0) or 0

    @staticmethod
    def cost_usd(input_tokens: float, output_tokens: float) -> float:
        # Formula: tokens x price per million / 1,000,000
        return (input_tokens * GROQ_INPUT_PRICE + output_tokens * GROQ_OUTPUT_PRICE) / 1_000_000


USAGE = UsageTracker()
