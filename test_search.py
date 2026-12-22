import unittest
from search import load, search


class HandbookTests(unittest.TestCase):
    def ask(self, question):
        return search(question, load())

    def test_old_rule_excluded(self):
        answer = self.ask("refund deadline")[1]
        self.assertEqual(answer, [("H2", load()[1]["answer"])])
        self.assertIn("14 days", answer[0][1])

    def test_synonym(self):
        self.assertEqual(self.ask("bike")[1][0][0], "H1")

    def test_ambiguity(self):
        status, candidates = self.ask("refund dog")
        self.assertEqual(status, "Clarify the topic")
        self.assertEqual({c[0] for c in candidates}, {"H2", "H4"})

    def test_unsupported_or_blank(self):
        for query in ["wifi", "  ", "the?", "fare refund platinum airport", "🚂", '"*(']:
            self.assertEqual(self.ask(query)[1], [])

    def test_conflicting_sources(self):
        pages = load()
        pages[-1]["active"] = True
        self.assertEqual(search("refund deadline", pages)[0], "Clarify the topic")

    def test_long_input(self):
        words = ["w" + "a" * i for i in range(31)]
        self.assertEqual(self.ask(" ".join(words[:30]))[0], "No supporting passage")
        self.assertEqual(self.ask(" ".join(words))[0], "Ask a shorter question")

    def test_weak_tie(self):
        self.assertEqual(self.ask("refund dog telescope comet nebula asteroid"),
                         ("Insufficient evidence", []))

    def test_vector_sources(self):
        from compare import vector_search
        self.assertEqual(vector_search("refund deadline", load())[1], [("H2", load()[1]["answer"])])
        self.assertFalse(vector_search("parking", load())[1])
