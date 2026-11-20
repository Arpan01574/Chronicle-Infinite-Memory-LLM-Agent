"""Start a private CLI chat. Run python app.py once to create a desktop workspace."""

import argparse
import asyncio
import json
from uuid import uuid4
from src.ui.client import ClientError, part
from src.core.service import cli_client, managed
import sys
from src.core.config import Settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--thread", default="cli")
    parser.add_argument("--ask", help="Answer one question then exit")
    parser.add_argument(
        "--trace", action="store_true", help="Write route and call counts to stderr"
    )
    parser.add_argument(
        "--allow-memory-writes",
        action="store_true",
        help="Allow session-only model edits from your direct messages",
    )
    parser.add_argument(
        "--allow-archive-writes",
        action="store_true",
        help="Allow archival note creation for this session",
    )
    args = parser.parse_args()
    cfg = Settings()
    with managed(cfg, attach=True) as address:
        return asyncio.run(chat(cfg, address, args))


async def chat(cfg, address, args):
    async with cli_client(address) as client:
        await client.ensure(args.thread)
        allow = []
        if args.allow_memory_writes:
            allow.append("working")
        if args.allow_archive_writes:
            allow.append("archive")
        if allow:
            await client.request(
                "POST", f"threads/{part(args.thread)}/consents", json={"allow": allow}
            )
        return await interact(client, cfg, args)


async def interact(client, cfg, args):
    if client.online:
        from src.retrieval.search import PROVIDER

        print(
            f"Online search enabled. /search sends the exact query to {PROVIDER}.",
            file=sys.stderr,
        )
    while True:
        try:
            prompt = args.ask if args.ask is not None else input("> ")
        except (EOFError, KeyboardInterrupt):
            return 0
        if prompt.strip() in {"/quit", "/exit"}:
            return 0
        if prompt == "/delete-thread CONFIRM":
            report = await client.request(
                "DELETE",
                f"threads/{part(args.thread)}",
                headers={"X-Confirm-Purge": args.thread},
            )
            pending = report["pending"]
            print(f"Thread deleted. {pending} items pending cleanup.")
            return int(bool(pending))
        result = await client.turn(args.thread, uuid4().hex, prompt)
        if args.trace and "routing" in result:
            print(json.dumps(result["routing"]), file=sys.stderr)
        if result.get("archive_id"):
            print("Archived note", result["archive_id"])
        if result["status"] != "ok":
            print(result.get("message") or result["status"], file=sys.stderr)
            if args.ask is not None:
                return 1
            continue
        print(result["answer"])
        if result.get("evidence") and not result.get("citations"):
            from src.retrieval.evidence import label

            print(
                "Retrieved passages",
                *(label(item) for item in result["evidence"]),
                sep="\n",
            )
        if result.get("pdf"):
            try:
                artifact = part(result["pdf"]["id"])
                exported = await client.request(
                    "POST",
                    f"threads/{part(args.thread)}/files/{artifact}/export",
                    json={},
                )
                print(cfg.root / "exports" / args.thread / exported["name"])
            except ClientError:
                print(
                    "PDF prepared. Delivery failed. Check export permissions.",
                    file=sys.stderr,
                )
                if args.ask is not None:
                    return 1
        if args.ask is not None:
            return int(result["status"] != "ok")


if __name__ == "__main__":
    import sqlite3

    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130) from None
    except (RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from None
    except (sqlite3.Error, OSError):
        raise SystemExit(
            "Local storage unavailable. Check workspace permissions and disk space."
        ) from None
