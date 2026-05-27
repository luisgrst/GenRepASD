from __future__ import annotations

import time
from contextlib import contextmanager


@contextmanager
def timer():
    start = time.time()
    out = {}
    try:
        yield out
    finally:
        out["seconds"] = time.time() - start

