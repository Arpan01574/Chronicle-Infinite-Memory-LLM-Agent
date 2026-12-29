"""Run the offline suite on an isolated reviewed source export."""

import argparse
from contextlib import chdir
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


FAST = {"baseline", "config", "doc_study", "grading", "privacy", "tools"}
GROUPS = ("fast", "integration", "cached", "browser", "ollama")


def target(group, root):
    if group in ("fast", "integration"):
        modules = {
            p.stem.removeprefix("test_") for p in (root / "src/tests").glob("test_*.py")
        }
        selected = FAST if group == "fast" else modules - FAST
        if not FAST <= modules or not selected:
            raise ValueError("Incomplete source export")
        return ["unittest", *("src.tests.test_" + name for name in sorted(selected))]
    if group == "cached":
        return [
            "unittest",
            "src.tests.test_evidence.Evidence.test_aurora",
            "src.tests.test_vectors.Persistence.test_cross_encoder_cached",
            "src.tests.test_virtual",
        ]
    if group == "browser":
        return ["src.tests.browser"]
    if group == "ollama":
        return ["src.tests.check_ollama"]
    raise ValueError("Unknown test group")


def main():
    from src.evaluation.provenance import export
    from src.core.config import PROJECT

    group = None
    if sys.argv[1:2] in (["--group"], ["--help"], ["-h"]):
        parser = argparse.ArgumentParser(
            description=__doc__,
            epilog="Without a group, use unittest discovery or pass unittest selectors.",
        )
        parser.add_argument("--group", choices=GROUPS)
        group = parser.parse_args().group
    # POSIX rmtree opens names such as "uploads" relative to a directory
    # descriptor. The audit event omits that descriptor. Keep both the test
    # process and the parent's cleanup outside either guarded project root.
    with (
        tempfile.TemporaryDirectory(prefix="chronicle-tests-") as work,
        chdir(work),
        tempfile.TemporaryDirectory(dir=Path(work).resolve(strict=True)) as temp,
    ):
        root = Path(temp)
        copy = root / "candidate"
        export(copy, documentation=False)
        # The UI starts from a separate working directory with just the project
        # on PYTHONPATH. Keep the audit hook on that path for this copy only.
        shutil.copyfile(
            copy / "src/tests/guard/sitecustomize.py", copy / "sitecustomize.py"
        )
        (copy / "src/evaluation/prompt.py").write_text(
            "# synthetic blocked sentinel", encoding="utf8"
        )
        (root / "ui").mkdir()
        env = dict(
            os.environ,
            # Windows runners can supply an 8.3 alias (RUNNER~1). Give every
            # child a canonical temp path before tempfile caches its choice.
            TMPDIR=str(root),
            TEMP=str(root),
            TMP=str(root),
            CHRONICLE_TEST_ORIGIN=str(PROJECT),
            CHAINLIT_APP_ROOT=str(root / "ui"),
            CHRONICLE_HOME=str(root / "owner"),
            CHRONICLE_ONLINE="0",
            # Existing cosine fixtures have fixed page sizes and synthetic vectors.
            # Cross-encoder tests enable the second stage explicitly.
            CHRONICLE_RERANK="0",
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONUTF8="1",
            HF_HUB_OFFLINE="1",
            ANONYMIZED_TELEMETRY="False",
            DO_NOT_TRACK="1",
            MPLCONFIGDIR=str(root / "mpl"),
            PYTHONPATH=os.pathsep.join((str(copy / "src/tests/guard"), str(copy))),
        )
        args = ["unittest", *(sys.argv[1:] or ["discover"])]
        if args[1] == "discover":
            # Anchor both default and explicit discovery paths in the export.
            paths = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
            paths.add_argument("-s", "--start-directory", default="src/tests")
            paths.add_argument("-t", "--top-level-directory", default=".")
            dirs, options = paths.parse_known_args(args[2:])
            args[2:] = [
                "-s",
                str(copy / dirs.start_directory),
                "-t",
                str(copy / dirs.top_level_directory),
                *options,
            ]
        if group:
            args = target(group, copy)
            env["CHRONICLE_TEST_CACHED_ENCODER"] = "1" if group == "cached" else "0"
        elif not sys.argv[1:]:
            env["CHRONICLE_TEST_CACHED_ENCODER"] = "0"
        return subprocess.call([sys.executable, "-B", "-m", *args], env=env)


if __name__ == "__main__":
    raise SystemExit(main())
