# Cost per answer

Model: openai/gpt-oss-20b. Prices: $0.075 per 1M input tokens, $0.3 per 1M output tokens (paid-price equivalent; the free tier was used).
Token counts come from the API usage data. Embeddings run locally and cost nothing.

| Question | Input tokens | Output tokens | Cost (USD) |
|---|---:|---:|---:|
| What is the pass mark for the course? | 1269 | 86 | 0.000121 |
| What BLEU score does the Transformer reach on the English-to-German translation task? | 1213 | 91 | 0.000118 |
| How many weekly assignments count towards the grade? | 1249 | 68 | 0.000114 |
| What is needed to earn a distinction? | 1263 | 200 | 0.000155 |
| How much is the capstone project worth in the final grade? | 1256 | 76 | 0.000117 |
| How long did the Transformer train for the English-to-French result? | 1154 | 68 | 0.000107 |
| Which temperature setting gives repeatable answers? | 0 | 0 | 0.000000 |
| What does an AI agent consist of? | 1330 | 159 | 0.000147 |
| Roughly how many characters of English make up one token? | 1117 | 84 | 0.000109 |
| How do I install uv on macOS or Linux? | 1304 | 138 | 0.000139 |

**Average over 10 questions:** 1116 input tokens, 97 output tokens, **$0.000113 per answer** (about $0.11 per 1,000 answers).
Questions where the model was called: 9 of 10.
