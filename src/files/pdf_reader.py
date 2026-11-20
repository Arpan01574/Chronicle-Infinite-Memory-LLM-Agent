"""Run pypdf only in a disposable parser process with resource limits."""

import json
import os
import sys

MEMORY = 384 * 1024 * 1024
MAX_TEXT = 250_000
MAX_PAGES = 100
MAX_BYTES = 5 * 1024 * 1024
TIMEOUT = 15


def limit_memory():
    if os.name != "nt":
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (MEMORY, MEMORY))
        return
    import ctypes as c
    from ctypes.wintypes import BOOL, HANDLE, DWORD

    class Basic(c.Structure):
        _fields_ = [
            ("user_time", c.c_int64),
            ("job_time", c.c_int64),
            ("flags", DWORD),
            ("min_set", c.c_size_t),
            ("max_set", c.c_size_t),
            ("active", DWORD),
            ("affinity", c.c_size_t),
            ("priority", DWORD),
            ("scheduling", DWORD),
        ]

    class Limits(c.Structure):
        _fields_ = [
            ("basic", Basic),
            ("io", c.c_uint64 * 6),
            ("process_memory", c.c_size_t),
            ("rest", c.c_size_t * 3),
        ]

    api = c.WinDLL("kernel32", use_last_error=True)
    api.CreateJobObjectW.restype = HANDLE
    api.GetCurrentProcess.restype = HANDLE
    api.SetInformationJobObject.argtypes = [HANDLE, c.c_int, c.POINTER(Limits), DWORD]
    api.SetInformationJobObject.restype = BOOL
    api.AssignProcessToJobObject.argtypes = [HANDLE, HANDLE]
    job = api.CreateJobObjectW(None, None)
    limits = Limits()
    limits.basic.flags = 0x100
    limits.process_memory = MEMORY
    if (
        not job
        or not api.SetInformationJobObject(job, 9, c.byref(limits), c.sizeof(limits))
        or not api.AssignProcessToJobObject(job, api.GetCurrentProcess())
    ):
        raise OSError("Parser memory limit unavailable")
    # The child owns this handle until its process exits.


def child():
    try:
        limit_memory()
    except Exception:
        return "limit_unavailable", []
    from io import BytesIO
    from pypdf import PdfReader

    raw = sys.stdin.buffer.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        return "oversize", []
    try:
        reader = PdfReader(BytesIO(raw), strict=True)
        if reader.is_encrypted:
            return "encrypted", []
        if len(reader.pages) > MAX_PAGES:
            return "oversize", []
        pages = []
        total = 0
        for page in reader.pages:
            text = page.extract_text() or ""
            total += len(text)
            if total > MAX_TEXT:
                return "oversize", []
            pages.append(text)
        if not any(text.strip() for text in pages):
            if any(
                page.get("/Resources") and page["/Resources"].get("/XObject")
                for page in reader.pages
            ):
                return "scanned", []
            return "blank", []
        return "ok", pages
    except (MemoryError, OverflowError):
        return "oversize", []
    except Exception:
        return "invalid", []


class Rejected(ValueError):
    pass


def read(raw, stop=None, timeout=TIMEOUT):
    import subprocess
    from concurrent.futures import ThreadPoolExecutor
    from time import monotonic
    from src.agent import control

    if len(raw) > MAX_BYTES:
        raise Rejected("oversize")
    if not raw.startswith(b"%PDF-"):
        raise Rejected("invalid")
    if stop and stop.is_set():
        raise InterruptedError()
    end = monotonic() + control.remaining(timeout)
    with (
        subprocess.Popen(
            [sys.executable, "-I", "-B", os.path.abspath(__file__)],
            env={
                key: os.environ[key]
                for key in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP", "TMPDIR")
                if key in os.environ
            },
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ) as proc,
        ThreadPoolExecutor(1) as pool,
    ):
        task = pool.submit(proc.communicate, raw)
        while not task.done():
            stopped = stop and stop.is_set()
            if stopped or monotonic() >= end:
                proc.kill()
                proc.wait()
                if stopped:
                    raise InterruptedError()
                raise Rejected("timeout")
            try:
                task.result(timeout=0.05)
            except TimeoutError:
                continue
        response, _ = task.result()
        if proc.returncode or not response:
            raise Rejected("parser_failed")
        status, pages = json.loads(response)
        if status != "ok":
            raise Rejected(status)
        return pages


if __name__ == "__main__":
    sys.stdout.buffer.write(json.dumps(child(), ensure_ascii=True).encode())
