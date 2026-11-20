"""Synthetic Chronicle checks."""

import os
from pathlib import Path

from src.tests.guard.sitecustomize import install

if os.getenv("CHRONICLE_HOME") and not os.getenv("CHRONICLE_TEST_GUARD"):
    os.environ["CHRONICLE_PRIVATE_HOME"] = os.environ["CHRONICLE_HOME"]
os.environ["CHRONICLE_TEST_GUARD"] = "1"
guard = str(Path(__file__).parent / "guard")
os.environ["PYTHONPATH"] = os.pathsep.join(
    filter(None, (guard, os.getenv("PYTHONPATH")))
)
install()
