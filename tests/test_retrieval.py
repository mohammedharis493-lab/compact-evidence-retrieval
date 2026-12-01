import unittest
from retrieval import Evidence, retrieve


class RetrievalTests(unittest.TestCase):
    def test_evidence_source_is_preserved(self):
        docs = [Evidence("a", "doc:1/page:2", "bank reconciliation"),
                Evidence("b", "doc:2/page:5", "contract change")]
        hits = retrieve("bank", docs)
        self.assertEqual([(h.key, h.source_ref) for h in hits], [("a", "doc:1/page:2")])

    def test_unknown_query_and_duplicates(self):
        docs = [Evidence("x", "src", "hello")]
        self.assertEqual(retrieve("unrelated", docs), ())
        with self.assertRaises(ValueError):
            retrieve("hello", docs * 2)


if __name__ == "__main__":
    unittest.main()
