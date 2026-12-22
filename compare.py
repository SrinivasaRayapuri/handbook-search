"""Compare two retrieval policies against one small fictional answer key."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from search import load, search, terms

QUESTIONS = [
    ("refund deadline", "H2"), ("can I take my bike", "H1"),
    ("missing luggage", "H3"), ("travelling with cats", "H4"),
    ("seat change", "H5"), ("bicycles", "H1"),
    ("dog carrier", "H4"), ("lost property", "H3"),
    ("wifi pricing", None), ("parking", None), ("refund dog", None),
    ("refund dog telescope comet nebula asteroid", None),
]


def vector_search(question, pages, minimum=0.22, margin=0.08):
    active = [p for p in pages if p["active"] is True]
    words = terms(question)
    if not active or not words or len(words) > 30:
        return "No supporting passage", []
    docs = [" ".join([p["topic"], p["tags"], p["answer"]]) for p in active]
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))
    vectors = vectorizer.fit_transform(docs)
    scores = cosine_similarity(vectorizer.transform([" ".join(words)]), vectors)[0]
    indices = scores.argsort()[::-1]
    best = indices[0]
    if scores[best] < minimum:
        return "Insufficient evidence", []
    if len(indices) > 1 and scores[best] - scores[indices[1]] < margin:
        return "Clarify the topic", []
    page = active[best]
    return "Handbook excerpt", [(page["id"], page["answer"])]


def compare(retrieve):
    pages = load()
    current = {p["id"]: p["answer"] for p in pages if p["active"]}
    hits = refusals = verified = answered = 0
    for question, expected in QUESTIONS:
        status, passages = retrieve(question, pages)
        ref = passages[0][0] if status == "Handbook excerpt" else None
        if ref:
            answered += 1
            verified += passages[0][1] == current.get(ref)
        if expected:
            hits += ref == expected
        else:
            refusals += ref is None
        print(f"{question:46} expected {expected or 'hold':4} got {ref or status}")
    total = sum(bool(ref) for _, ref in QUESTIONS)
    print(f"Correct rule {hits}/{total} | verbatim citations {verified}/{answered} | "
          f"correct holds {refusals}/{len(QUESTIONS) - total}")


if __name__ == "__main__":
    for method in (search, vector_search):
        print(method.__name__)
        compare(method)
