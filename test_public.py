import unittest, tempfile
from bench.run import score, corpus
from mneme.local import open_store


class Tests(unittest.TestCase):
    def test_correction(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = open_store(tmp)
            for value in ["Oslo", "Lima"]:
                db.save(
                    "The Atlas office is in " + value,
                    memory_key="atlas.office",
                    value=value,
                    deduplicate=False,
                )
            hits = [m.content for m, _ in db.search("Atlas office")]
            self.assertIn("The Atlas office is in Lima", hits)
            self.assertNotIn("The Atlas office is in Oslo", hits)

    def test_metrics(self):
        data, labels = corpus()
        rows = [dict(ids=[gold], ms=1) for gold, _, _ in labels]
        self.assertEqual(score(rows, labels)["mrr5"], 1)
        self.assertEqual(len(data["queries"]), len(labels))
        with self.assertRaises(ValueError):
            score(rows[:-1], labels)
