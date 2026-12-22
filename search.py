"""Search the fictional Harbourlight Rail handbook with SQLite FTS5."""
import argparse
import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path

IGNORE = set("how do i a an is when the my can you for to on what your are in of does it where".split())


def terms(query):
    return sorted(set(re.findall("[a-z]+", query.lower())) - IGNORE)


def search(query, pages):
    """Rank by BM25, then require enough matching terms and a distinct topic."""
    words = terms(query)
    if not words:
        return "No search terms", []
    if len(words) > 30:
        return "Ask a shorter question", []
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE VIRTUAL TABLE guide USING fts5(id UNINDEXED, topic, tags, answer)")
        db.executemany("INSERT INTO guide VALUES (?, ?, ?, ?)", (
            (p["id"], p["topic"], p["tags"], p["answer"])
            for p in pages if p["active"] is True
        ))
        expression = " OR ".join(f'"{word}"' for word in words)
        rows = db.execute(
            "SELECT * FROM guide WHERE guide MATCH ? ORDER BY bm25(guide,0,4,2,1), id",
            (expression,),
        ).fetchall()
    candidates = []
    for ref, topic, tags, answer in rows:
        matches = set(words) & set(terms(f"{topic} {tags} {answer}"))
        if matches:
            candidates.append((len(matches), ref, topic, answer))
    if not candidates:
        return "No supporting passage", []
    best = max(c[0] for c in candidates)
    top = [row[1:] for row in candidates if row[0] == best]
    if best * 2 < len(words):
        return "Insufficient evidence", []
    if len(top) > 1:
        return "Clarify the topic", [(ref, topic) for ref, topic, _ in top]
    ref, _, answer = top[0]
    return "Handbook excerpt", [(ref, answer)]


def load():
    return json.loads(Path(__file__).with_name("guide.json").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?", default="What is the refund deadline?")
    status, passages = search(parser.parse_args().question, load())
    print(status)
    for source, text in passages:
        print(f"[{source}] {text}")
