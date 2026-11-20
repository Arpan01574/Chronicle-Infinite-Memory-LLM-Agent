"""Generate a complete PDF in memory. Only publish it after successful rendering."""

from io import BytesIO
from pathlib import Path
import os
import re
import threading
from uuid import uuid4

from reportlab import __file__ as reportlab_path
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

_lock = threading.Lock()


def render(filename, content):
    title = re.sub(r"(?i)(\.pdf)+$", "", filename.strip())
    if (
        not title
        or len(title) > 100
        or re.search(r'[\\/:*?"<>|\x00-\x1f]', title)
        or title in (".", "..")
        or not content.strip()
        or len(content) > 16000
    ):
        raise ValueError("Invalid PDF title or body")
    if re.match(r"(?i)^(con|prn|aux|nul|com\d|lpt\d)(\.|$)", title):
        raise ValueError("Reserved title")
    content = content.expandtabs().replace("\r", "")
    fonts = [
        os.getenv("CHRONICLE_FONT"),
        "C:/Windows/Fonts/segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        Path(reportlab_path).parent / "fonts/Vera.ttf",
    ]
    with _lock:
        for i, path in enumerate(fonts):
            if not path or not Path(path).is_file():
                continue
            face = TTFont(f"Chronicle{i}", str(path))
            if all(
                ord(c) in face.face.charToGlyph for c in title + content if c != "\n"
            ):
                break
        else:
            raise ValueError(
                "Set CHRONICLE_FONT to a licensed TTF supporting all characters"
            )
        pdfmetrics.registerFont(face)
        buf = BytesIO()
        doc = Canvas(buf, pagesize=A4)
        doc.setTitle(title)
        w, h = A4

        def header():
            doc.setFillColorRGB(0.05, 0.16, 0.25)
            doc.rect(0, h - 64, w, 64, fill=1, stroke=0)
            doc.setFillColorRGB(0.65, 0.95, 0.95)
            doc.setFont(face.fontName, 13)
            doc.drawString(42, h - 40, "CHRONICLE    /    " + str(doc.getPageNumber()))
            doc.setFillColorRGB(0.05, 0.16, 0.25)
            return h - 104

        y = header()
        for block, size in [(title, 18), (content, 11)]:
            for paragraph in block.split("\n"):
                for line in simpleSplit(paragraph, face.fontName, size, w - 84) or [""]:
                    while True:
                        if y < 52:
                            doc.showPage()
                            y = header()
                        n = len(line)
                        while (
                            n > 1
                            and pdfmetrics.stringWidth(line[:n], face.fontName, size)
                            > w - 84
                        ):
                            n = max(
                                1,
                                int(
                                    n
                                    * (w - 84)
                                    / pdfmetrics.stringWidth(
                                        line[:n], face.fontName, size
                                    )
                                ),
                            )
                        doc.setFont(face.fontName, size)
                        doc.drawString(42, y, line[:n])
                        y -= size + 6
                        line = line[n:]
                        if not line:
                            break
            y -= 10
        doc.save()
        value = buf.getvalue()
        return {
            "id": uuid4().hex,
            "name": title + ".pdf",
            "content": value,
            "size": len(value),
        }


def save_cli(session, pdf):
    from src.storage.store import Store
    from src.storage.operations import live
    from hashlib import sha256

    store = Store(session)
    root = session.cfg.root / "exports" / session.thread
    from src.storage.retention import register

    # Commit the intended file paths before writing either copy.
    with store.transaction() as db:
        live(db, session.thread)
        planned = db.execute(
            "SELECT * FROM artifacts WHERE thread=? AND id=?",
            (session.thread, pdf["id"]),
        ).fetchone()
        if (
            not planned
            or planned["name"] != pdf["name"]
            or planned["content"] != pdf["content"]
        ):
            raise PermissionError("Export expired")
        target = root / (planned["id"] + "-" + planned["name"])
        for managed in (target, target.with_suffix(".part")):
            register(
                db,
                session.cfg,
                session.thread,
                managed,
                planned["content"],
                planned["mid"],
            )
    with store.transaction() as db:
        live(db, session.thread)
        item = db.execute(
            """SELECT * FROM artifacts WHERE thread=? AND id=?""",
            (session.thread, pdf["id"]),
        ).fetchone()
        if not item or item["name"] != pdf["name"] or item["content"] != pdf["content"]:
            raise PermissionError("Export expired")
        if root.resolve() != root or root.is_symlink() or root.is_junction():
            raise PermissionError("Unsafe export directory")
        root.mkdir(parents=True, exist_ok=True)
        path = root / (item["id"] + "-" + item["name"])
        tmp = path.with_suffix(".part")
        if path.is_symlink() or tmp.is_symlink():
            raise PermissionError("Unsafe file")
        if path.exists():
            if (
                path.stat().st_size != len(item["content"])
                or sha256(path.read_bytes()).digest()
                != sha256(item["content"]).digest()
            ):
                raise FileExistsError("Different export exists")
        elif item["delivery"] == "published":
            raise PermissionError("Export no longer available")
        else:
            if tmp.exists():
                if tmp.read_bytes() != item["content"]:
                    raise FileExistsError("Unexpected temporary export")
                tmp.unlink()
            try:
                with tmp.open("xb") as out:
                    out.write(item["content"])
                    out.flush()
                    os.fsync(out.fileno())
                os.link(tmp, path)
            finally:
                tmp.unlink(missing_ok=True)
        db.execute(
            "UPDATE artifacts SET delivery='published' WHERE id=?", (item["id"],)
        )
        db.execute(
            "DELETE FROM managed_files WHERE path=?",
            (tmp.relative_to(session.cfg.root).as_posix(),),
        )
    return path
