"""Explicit loopback metadata preflight. Never request a generated answer."""

from src.core.config import Settings
from src.core.health import model_identity, ModelUnavailable


def main():
    try:
        model_identity(Settings(online=False))
    except ModelUnavailable as exc:
        print(str(exc))
        return 1
    print("Local model identity and context verified. No generation requested.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
