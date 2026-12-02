import os
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def data_lock(directory: Path):
    with (directory / ".maintenance.lock").open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError("数据目录正在使用，请先停止服务或维护操作") from error
        else:
            import fcntl

            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError("数据目录正在使用，请先停止服务或维护操作") from error
        yield
