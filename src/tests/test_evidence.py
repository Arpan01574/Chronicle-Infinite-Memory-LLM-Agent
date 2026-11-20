"""Offline controls and an optional cached-encoder check of the Aurora fixture."""

import json
import os
import numpy as np

from src.agent.runtime import MemoryAgent
from src.core.config import Settings
from src.retrieval.documents import Documents
from src.retrieval.evidence import Selection, intent, supported
from src.core.identity import local_session
from src.files.pdf import render
from src.tests.support import Sandbox

AURORA = "Project Aurora is a local project tracker. Its backend uses Python, FastAPI and SQLite. The total budget for Project Aurora is INR 250,000."
QUERIES = (
    "What is its budget?",
    "What is the budget for Project Aurora?",
    "Who is the vendor for Project Aurora?",
    "Who is the vendor?",
)


def claim(key, quote):
    return json.dumps(dict(claims=[dict(id=key, quote=quote)]))


class Evidence(Sandbox):
    def setUp(self):
        super().setUp()
        (self.root / "owner.json").write_text('{"owner":"sam"}')
        self.session = local_session(Settings(), "thread")

        def embed(batch):
            values = np.zeros((len(batch), 384))
            for index, item in enumerate(batch):
                values[index, 1 if "garden" in item else 0] = 1
            return values

        self.docs = Documents(self.session, embed)
        from src.retrieval.vectors import owned

        self.enterContext(owned(self.docs.store))
        self.agent = MemoryAgent(self.session, self.model, self.docs)

    def put(self, name, data):
        path = self.root / name
        path.write_bytes(data if isinstance(data, bytes) else data.encode())
        report = self.docs.add(path, name)
        self.assertEqual(report["status"], "indexed")
        return report["version"]

    def test_a_verbatim_related_quote_can_still_miss_the_relation(self):
        for query, text, expected in (
            ("Who designed the bridge?", "The bridge opens on Fridays.", "unsupported"),
            (
                "Who designed the bridge?",
                "The bridge was designed by Lee.",
                "supported",
            ),
            ("What was used before Go?", "Services run on Go.", "unsupported"),
            ("What was used before Go?", "Go replaced Perl.", "supported"),
            ("What does a ticket cost?", "A ticket costs 7 credits.", "supported"),
        ):
            with self.subTest(query=query, text=text):
                row = dict(
                    id="x", text=text, source="designed before.txt", version="v", page=1
                )
                answer, refs, state = supported(claim("x", text), query, [row])
                self.assertEqual(state, expected)
                self.assertEqual(refs, ["x"] if expected == "supported" else [])

    def test_each_quote_must_address_a_single_relationship(self):
        row = dict(
            id="1",
            source="history",
            version="v1",
            page=1,
            text="The hall was designed by Jo. The hall opens at nine.",
        )
        question = "Who designed the hall?"
        raw = json.dumps(
            {
                "claims": [
                    {"id": "1", "quote": "designed by Jo"},
                    {"id": "1", "quote": "opens at nine"},
                ]
            }
        )
        self.assertEqual(supported(raw, question, [row])[2], "unsupported")
        self.assertEqual(
            supported(raw, question + " When does it open?", [row])[2], "supported"
        )
        self.assertEqual(
            supported(claim("1", "designed by Jo"), question, [row])[2],
            "supported",
        )

    def test_aurora(self):
        if os.environ.get("CHRONICLE_TEST_CACHED_ENCODER") == "1":
            self.docs.embed = None
        version = self.put("example.pdf", render("Project Aurora", AURORA)["content"])
        for q in QUERIES:
            first = self.docs.search(q)
            raw = self.docs.trace["raw"]
            self.model.return_value = claim(version + ".0", "INR 250,000")
            out = self.agent.chat("/ask " + q)
            record = out["searches"][0]
            self.assertEqual((record["query"], record["raw"]), (q, raw))
            self.assertEqual([h["id"] for h in first], record["returned"])
            self.assertEqual(record["returned"], [h["id"] for h in out["evidence"]])
            self.assertEqual(intent("/ask   " + q).query, q)
            if "vendor" in q:
                self.assertIn(out["support"], {"unsupported", "no_match"})
                self.assertNotIn("250,000", out["answer"])
            elif first:
                self.assertEqual(out["support"], "supported")
                self.assertIn("example.pdf", out["answer"])
            if self.docs.embed is None:
                print(round(raw[0][1], 4), out["support"])
        self.agent.store.settings(retrieval=False)
        self.assertEqual(self.agent.chat("/ask price")["status"], "disabled")

    def test_grounded_retry_can_answer_without_another_search(self):
        key = self.put("brief.txt", "The ferry leaves at nine.")
        self.model.side_effect = [
            '{"tool":"claims","claims":[]}',
            json.dumps(
                {"claims": [{"id": key + ".0", "quote": "The ferry leaves at nine."}]}
            ),
        ]
        out = self.agent.chat("/ask When does the ferry leave?")
        self.assertEqual(out["support"], "supported")
        self.assertEqual(out["citations"], [key + ".0"])
        self.assertEqual(len(out["searches"]), 1)
        self.assertIn("return claims directly", str(self.model.call_args))
        self.assertEqual([a["tool"] for a in out["actions"]], ["invalid_request"])

    def test_initial_lookup_exposes_real_offset_only_when_available(self):
        from src.retrieval.documents import TOP_K

        for number in range(TOP_K + 1):
            self.put(f"source{number}.txt", f"Room {number} opens at noon.")
        query = "When do rooms open?"
        self.model.side_effect = [
            json.dumps(
                dict(
                    tool="search_knowledge_base",
                    args=dict(query=query, offset=str(TOP_K)),
                )
            ),
            '{"claims":[]}',
        ]
        out = self.agent.chat("/ask " + query)
        self.assertEqual(len(out["searches"]), 2)
        first, second = (
            call.args[0][0]["content"] for call in self.model.call_args_list
        )
        self.assertIn(f'offset "{TOP_K}"', first)
        self.assertNotIn("offset", second)
        self.assertEqual(out["support"], "unsupported")

    def test_second_search(self):
        first = self.put("one.txt", "look elsewhere")
        second = self.put("two.txt", "The garden budget is 47 credits.")
        self.model.side_effect = [
            json.dumps(dict(tool="search_knowledge_base", args=dict(query="garden"))),
            claim(second + ".0", "47 credits"),
        ]
        out = self.agent.chat("/ask What is the budget?")
        self.assertEqual(out["support"], "supported")
        self.assertEqual(out["citations"], [second + ".0"])
        self.assertEqual(
            [r["query"] for r in out["searches"]], ["What is the budget?", "garden"]
        )
        self.assertEqual({r["version"] for r in out["evidence"]}, {first, second})
        self.assertEqual(out["searches"][1]["windows"][-1]["packed"], [second + ".0"])
        self.assertIn("47 credits", str(self.model.call_args))
        self.assertIn("two.txt", out["answer"])
        self.assertNotIn("one.txt", out["answer"])

    def test_negative_controls(self):
        rows = [
            dict(
                id=str(i),
                version="version",
                source="doc",
                page=1,
                text=f"The budget is {n} credits.",
            )
            for i, n in enumerate([5, 8])
        ]
        for wrong in (
            claim("0", "8 credits"),
            claim("2", "5 credits"),
            "Northwind",
            "No evidence",
        ):
            self.assertEqual(supported(wrong, "budget?", rows)[2], "unsupported")
        self.assertEqual(
            supported(claim("1", "8 credits"), "budget?", rows)[2], "conflict"
        )
        self.assertEqual(
            supported(claim("1", "8 credits"), "vendor?", rows)[2], "unsupported"
        )

    def test_numbered_heading_is_not_a_second_amount(self):
        row = dict(
            id="1",
            source="memo",
            version="v",
            page=1,
            text="## 02   Budget and allocation\n\nThe budget is INR 40.",
        )
        self.assertEqual(supported("INR 40", "budget?", [row])[2], "supported")
        row["text"] = "## 02   Budget INR 30\n\nThe budget is INR 40."
        self.assertEqual(supported("INR 40", "budget?", [row])[2], "conflict")

    def test_multiple_requested_sentences(self):
        rows = [
            dict(
                id="1",
                source="brief",
                version="v",
                page=1,
                text="Project Frost runs locally. It uses Python. The total budget is INR 40.",
            )
        ]
        raw = json.dumps(
            dict(
                claims=[
                    dict(id="1", quote=q)
                    for q in ("runs locally", "uses Python", "INR 40")
                ]
            )
        )
        question = "What is Project Frost, which technology does it use and what is the budget?"
        self.assertEqual(supported(raw, question, rows)[2], "supported")
        self.assertEqual(supported(raw, "What is the budget?", rows)[2], "unsupported")
        self.assertEqual(
            supported(raw, question + " Who is the vendor?", rows)[2], "unsupported"
        )
        self.assertEqual(
            supported(claim("1", "uses Python"), question, rows)[2], "unsupported"
        )

    def test_adjacent_sentences_in_one_claim(self):
        question = (
            "What is Project Frost, which tools does it use and what is the budget?"
        )
        description = "Frost runs locally. It uses Python and a local model."
        amount = "The budget is INR 40."
        row = dict(
            id="1",
            version="v",
            source="brief",
            page=1,
            text="Overview\nFrost runs locally. It uses Python\nand a local model. "
            + amount,
        )

        def answer(text, rows, prompt=question):
            raw = json.dumps(
                dict(claims=[dict(id="1", quote=q) for q in (text, amount)])
            )
            return supported(raw, prompt, rows)

        output, ids, status = answer(description, [row])
        self.assertEqual((status, ids), ("supported", ["1", "1"]))
        self.assertIn("Python\nand a local model.", output)
        self.assertIn(amount, output)
        self.assertEqual(
            answer(description, [row], "What is the budget?")[2], "unsupported"
        )
        self.assertEqual(
            answer(description, [row], question + " Who is the vendor?")[2],
            "unsupported",
        )
        for changed in (" Not anymore. ", "\n\n", " Additional context. "):
            altered = dict(row, text=row["text"].replace(". It", "." + changed + "It"))
            self.assertEqual(answer(description, [altered])[2], "unsupported")
        wrong = description.replace("Python", "Rust")
        self.assertEqual(answer(wrong, [row])[2], "unsupported")
        foreign = dict(row, id="2", text=wrong)
        self.assertEqual(answer(wrong, [row, foreign])[2], "unsupported")
        conflict = dict(row, id="3", text="The budget is INR 80.")
        self.assertEqual(answer(description, [row, conflict])[2], "conflict")

    def test_multiple_files(self):
        selection = Selection(summary=True)
        for n in range(5):
            name = f"file{n}.txt"
            selection.include(name, self.put(name, "内容." * 250 + " marker " + str(n)))
        self.model.return_value = "unverified"
        out = self.agent.chat("documents", selected=selection)
        self.assertEqual(out["support"], "extractive")
        self.assertEqual(len(out["coverage"]), 5)
        self.assertTrue(all(not item["omitted"] for item in out["coverage"].values()))
        self.assertGreater(out["diagnostics"]["calls"], 1)
        for n in range(5):
            self.assertIn("marker " + str(n), out["answer"])
        self.assertNotIn("unverified", out["answer"])

    def test_last_page_and_drop(self):
        from reportlab.pdfgen.canvas import Canvas
        from io import BytesIO

        dest = BytesIO()
        pdf = Canvas(dest)
        for line in ["early detail", "the final marker"]:
            pdf.drawString(45, 500, line)
            pdf.showPage()
        pdf.save()
        key = self.put("final.pdf", dest.getvalue())
        self.model.return_value = "unknown"
        out = self.agent.chat(
            "/summarize", selected=Selection({"final.pdf": key}, summary=True)
        )
        self.assertIn("the final marker", out["answer"])
        self.assertEqual(out["evidence"][-1]["page"], 2)
        self.assertEqual(self.agent.chat("/ask " + "x" * 4100)["status"], "size")
