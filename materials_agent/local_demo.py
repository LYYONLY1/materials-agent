"""Loopback server and sample shared by offline acceptance runs."""

import socket
from contextlib import contextmanager
from threading import Thread
from time import monotonic, sleep

import uvicorn

COPPER = """4
Copper FCC
Cu 0.12 0.04 0.06
Cu 0 1.805 1.805
Cu 1.805 0 1.805
Cu 1.805 1.805 0
"""


@contextmanager
def loopback_server(app):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(app, port=port, log_level="error"))
        thread = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            deadline = monotonic() + 10
            while not server.started:
                if not thread.is_alive() or monotonic() >= deadline:
                    raise RuntimeError("Local demo server did not start")
                sleep(0.05)
            yield f"http://127.0.0.1:{port}"
        finally:
            server.should_exit = True
            thread.join(timeout=5)
