from src.tests.support import Sandbox, PROJECT
import socket


class Guards(Sandbox):
    def test_isolation(self):
        self.assertTrue(self.db.is_file())
        with self.assertRaises(AssertionError):
            (PROJECT / "src/evaluation/prompt.py").read_text()
        with self.assertRaises(AssertionError):
            (PROJECT / "data/chronicle.sqlite3").read_text()
        with self.assertRaises(AssertionError):
            (self.root.parent / "guard-test.txt").write_text("must not be written")
        with self.assertRaises(AssertionError):
            with socket.socket() as s:
                s.connect(("127.0.0.1", 1))

    def test_no_redundant_tail_chunk(self):
        from src.retrieval.documents import chunk_text

        self.assertEqual(list(map(len, chunk_text("x" * 950))), [500, 500])
