"""Interface language. The page sends it with every request, and each request has its own thread."""
from contextvars import ContextVar

LINGUA = ContextVar("lingua", default="it")


def tx(it, en):
    return it if LINGUA.get() == "it" else en
