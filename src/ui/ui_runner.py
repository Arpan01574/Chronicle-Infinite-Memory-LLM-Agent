"""Run Chainlit only while the launcher holds the other end of stdin."""

import os
import runpy
import threading


def watch_launcher():
    try:
        while os.read(0, 1):
            pass
    finally:
        # The UI has no durable writes to flush. Django owns the workspace.
        os._exit(0)


if __name__ == "__main__":
    threading.Thread(target=watch_launcher, daemon=True).start()
    runpy.run_module("chainlit", run_name="__main__")
