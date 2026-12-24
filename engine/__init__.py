"""Interface language. The page sends it with every request, and each request has its own thread."""
from contextvars import ContextVar

LANG = ContextVar("lang", default="it")


def tx(it, en):
    return it if LANG.get() == "it" else en
