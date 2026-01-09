"""
Lightweight stub for the Pathway API used in this project.
Real Pathway wheels are unavailable on Windows; this stub allows imports to
succeed for modules that only rely on type hints or unused helpers. Any
execution of Pathway-dependent functions will raise to avoid silent misuse.
"""

class Table:  # minimal placeholder
    pass

class _NotImplementedFS:
    def read(self, *_, **__):  # pragma: no cover
        raise NotImplementedError("Pathway FS read is not supported in this environment")

class _NotImplementedIO:
    def __init__(self):
        self.fs = _NotImplementedFS()

io = _NotImplementedIO()

class _This:
    def __init__(self):
        self._metadata = None
        self.data = None

this = _This()

def apply(*_, **__):  # pragma: no cover
    raise NotImplementedError("Pathway apply is not supported in this environment")
