"""Index explicit PDF, Markdown and text inputs into the selected conversation."""

import argparse
import asyncio
from src.ui.client import ClientError, part
from src.core.service import cli_client, managed
from pathlib import Path
from src.core.config import Settings


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?")
    parser.add_argument("--thread", default="cli")
    parser.add_argument("--replace", metavar="PREVIOUS_NAME")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild existing index with optional new inputs",
    )
    args = parser.parse_args(argv)
    cfg = Settings()
    inputs = []
    if args.source:
        path = args.source.resolve()
        if (
            args.source.is_symlink()
            or not path.exists()
            or path.is_relative_to(cfg.root.resolve())
            or (path.is_dir() and cfg.root.resolve().is_relative_to(path))
        ):
            parser.error("Choose an existing input separate from Chronicle data")
        inputs = (
            sorted(p for p in path.iterdir() if p.is_file() and not p.is_symlink())
            if path.is_dir()
            else [path]
        )
        if (
            not inputs
            or len(inputs) > cfg.max_files
            or sum(p.stat().st_size for p in inputs) > cfg.max_files * cfg.max_bytes
        ):
            parser.error("Choose one to five files totaling at most 25 MiB")
        if args.rebuild and any(
            p.suffix.lower() not in {".md", ".txt", ".pdf"}
            or p.stat().st_size > cfg.max_bytes
            for p in inputs
        ):
            parser.error("Validate inputs before requesting a rebuild")
    if (not args.rebuild and not inputs) or (args.replace and len(inputs) != 1):
        parser.error("Supply a source or --rebuild. Replace one document at a time.")
    with managed(cfg, attach=True) as address:
        return asyncio.run(ingest(cfg, address, args, inputs))


async def ingest(cfg, address, args, inputs):
    async with cli_client(address) as client:
        await client.ensure(args.thread)
        if args.rebuild:
            result = await client.request(
                "POST", f"threads/{part(args.thread)}/rebuild", json={}
            )
            print("Rebuilt", result["rebuilt"], "documents")
        failed = False
        for src in inputs:
            try:
                with src.open("rb") as stream:
                    content = stream.read(cfg.max_bytes + 1)
                if len(content) > cfg.max_bytes:
                    raise ClientError(
                        413, "size", next_action="Split the file into smaller inputs."
                    )
                result = await client.upload(
                    args.thread, src.name, content, args.replace
                )
            except ClientError as error:
                print(src.name, error.code, str(error))
                failed = True
                continue
            except OSError:
                print(src.name, "read_failed", "Check path and file permissions.")
                failed = True
                continue
            print(
                src.name,
                result["status"],
                result["chunks"],
                result["canonical"] or "-",
                result["version"] or "-",
                result["next_action"],
            )
            failed |= result["status"] not in ("indexed", "duplicate")
        return int(failed)


if __name__ == "__main__":
    import sqlite3

    try:
        raise SystemExit(main())
    except (RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from None
    except (sqlite3.Error, OSError):
        raise SystemExit(
            "Local storage unavailable. Check workspace permissions and disk space."
        ) from None
