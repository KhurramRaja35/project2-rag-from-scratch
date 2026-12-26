import os
from pathlib import Path

from dotenv import load_dotenv

# Project ka root folder (jahan yeh file rakhi hai). Sab paths isi se bante hain.
ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")  # .env se keys load hoti hain, code mein nahi likhi jaati

DOCS_DIR = ROOT / "docs"      # documents yahan hain
INDEX_DIR = ROOT / "index"    # vectors aur chunks yahan save hote hain

EMBEDDING_MODEL = "all-MiniLM-L6-v2"   # free, laptop par chalta hai
CHUNK_SIZE = 800       # characters per chunk (evaluation se check hoga)
CHUNK_OVERLAP = 150    # agle chunk mein pichle ke itne characters dobara aate hain
TOP_K = 5              # kitne chunks model ko dene hain
MIN_SCORE = 0.30       # isse kam cosine score: documents mein jawab nahi hai

# Kaun sa retriever chalega: "vector", "bm25" ya "hybrid". Evaluation ke baad behtar wala choose ho ga.
RETRIEVER = os.getenv("RETRIEVER", "hybrid")
RRF_K = 60             # hybrid search mein ranks jorne ka constant

GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
# Groq ke prices (USD per 1M tokens). Groq ke pricing page se dobara check karna.
GROQ_INPUT_PRICE = 0.075
GROQ_OUTPUT_PRICE = 0.30


def required_env(name: str) -> str:
    # Zaroori value. Na mile to saaf message ke saath ruk jaye ga.
    value = os.getenv(name, "").strip()
    if not value or value.lower().startswith("replace"):
        raise RuntimeError(f"Missing configuration: set {name} in your .env file.")
    return value
