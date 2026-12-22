# Should a rail handbook answer this question?

A passenger asks about “bicycles”. An exact word search misses the singular “bicycle”. Character vectors recover it, but they also return a refund rule for the ambiguous query “refund dog”.

## Run locally

Use Python 3.14 with SQLite FTS5 and an isolated environment. Install the pinned dependency once.

```sh
python3 -m pip install -r requirements.txt
python3 search.py "refund deadline"
python3 compare.py
python3 -m unittest -v
```

Both methods use the same five active fictional passages. The obsolete 30-day refund rule is excluded before indexing. The current rule H2 says 14 days.

| Policy | Right rule on answerable questions | Verbatim active citations | Correctly held back |
|---|---:|---:|---:|
| SQLite keyword search | 6/8 | 6/6 | 4/4 |
| Character TF-IDF vectors | 8/8 | 10/10 | 2/4 |

A citation can be accurate while answering the wrong question. On this small development set, both methods made ten correct decisions out of twelve. The costs of the two error types may differ.

[search.py](search.py) orders candidates with BM25, then selects by distinct query terms matched. It requires at least half the terms before handling ties. [compare.py](compare.py) compares TF-IDF vectors of 3–5 character fragments by cosine similarity. It requires a minimum score and a margin over the next match. This measures spelling overlap. Unrelated synonyms can still fail. Both implementations return literal passages and run in memory.

## Generate a cited answer

Run `python3 grounded.py` to replay [the recorded answers](answers.json). To collect new responses with Gemma 4 12B installed in a running local Ollama, use `python3 grounded.py --record fresh.json`. The original recording is preserved.

Both retrievers must agree on one active passage. The generator sees a question of at most 300 characters and an excerpt of at most 400. It must return the source ID and one complete sentence. The verifier rejects changed text, unsupported IDs and malformed responses. An unavailable model sends the question to review. The trace includes the exact context, model output, status and elapsed time.

On 12 fictional questions, six answers cited the correct page, two answerable questions were held and all four ambiguous or unsupported questions were held before generation. Six local requests ran. For “can I take my bike” the model quoted the folding-bike exception. That is a genuine citation but an incomplete answer. The replay displays the full rule beside partial extracts. Correct source selection is only one part of answer quality.

## Try a change

In a practice copy, raise the vector margin from 0.08 to 0.18. Replay the same 12 questions. Record which good answers disappear and whether both ambiguous questions are held back. Use fresh questions before choosing a production threshold.

**Interview question** · Would you accept two more correct answers at the cost of two unsupported ones? Explain which error is harder to reverse and how you would test your choice.

## Project context

This independent prototype uses fictional examples. The portfolio owner set the problem and scope. AI coding tools assisted with implementation, tests and documentation. Results describe the bundled examples only.
