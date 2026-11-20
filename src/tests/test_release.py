"""Validate the development checks with disposable files and frozen inputs."""

import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from src.evaluation.dataset import corpus, digest, plan
from src.tests import check_release


class Release(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()

    def test_undeclared_and_missing(self):
        module = self.root / "service.py"
        module.write_text("import missing_dependency", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "Undeclared"):
            check_release.check_imports("src/core/service.py", module, [set()])
        groups = check_release.GROUPS
        paths = {n: self.root / n for n in groups}
        paths[groups[0]].write_text("sample==1.0", encoding="utf8")
        with patch("src.tests.check_release.version", return_value="1.1"):
            with self.assertRaisesRegex(ValueError, "sample"):
                check_release.pins(paths)

    def test_evaluation_dependencies_are_separate_from_runtime(self):
        module = self.root / "charts.py"
        module.write_text("import matplotlib", encoding="utf8")
        groups = [set(), {"matplotlib"}, {"matplotlib", "playwright"}]
        check_release.check_imports("src/evaluation/charts.py", module, groups)
        with self.assertRaisesRegex(ValueError, "matplotlib"):
            check_release.check_imports("src/agent/tools.py", module, groups)
        module.write_text("import playwright", encoding="utf8")
        check_release.check_imports("src/evaluation/rehearse.py", module, groups)
        with self.assertRaisesRegex(ValueError, "playwright"):
            check_release.check_imports("src/evaluation/charts.py", module, groups)

    def test_rendered_references(self):
        target = self.root / "quick.md"
        target.write_text("## First run", encoding="utf8")
        page = self.root / "intro.md"
        paths = {p.name: p for p in (page, target)}
        page.write_text("[Start](quick.md#first-run)", encoding="utf8")
        self.assertEqual(check_release.check_links(paths), 2)
        for href in (
            "quick.md#old-title",
            "missing.png",
            "../personal.txt",
            "file:///tmp/file",
            "//outside.invalid",
        ):
            page.write_text(f'<img src="{href}">', encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Unresolved"):
                check_release.check_links(paths)

    def test_frozen_protocol(self):
        # A change in selection, labels or source text requires a reviewed update.
        for suite, expected in {
            "regression": "62a613b1c15e5245f42101fdb872bf152ac30ba571246ec86ceaf69c03f1f9fd",
            "calibration": "f08de70d2b94fe2e26e2b7180cd098fb25715b427d149da8de2deea2ad58a939",
            "heldout": "f31ea4bd5d7536932b1a870eabaeb781c84e2eac9c273e9fd80b76b2f6904717",
        }.items():
            with self.subTest(suite=suite):
                self.assertEqual(digest(plan(corpus(), suite=suite)), expected)
