"""
Compatibility entry point: the launcher progress report moved to the `local-launcher` package as
`local_launcher.progress` (same options). `python -m naturenet.misc.launcher_progress ...` still works.
"""
import sys

from local_launcher import progress as _impl

if __name__ == "__main__":
    sys.exit(_impl.main())
else:
    sys.modules[__name__] = _impl
