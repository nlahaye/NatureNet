"""
Provenance helpers: file checksums and the git tag / SHA of every split repository a run used.

The split hygiene rules ask every reported result to record the tag or SHA of each repo; ``code_versions()`` does
that for the installed (or PYTHONPATH) packages and is written into every manifest / run_meta.json here.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import importlib
import os
import subprocess

DEFAULT_PACKAGES = ("naturenet", "local_launcher", "sit_fuse", "eo_data_pull", "reptaxonomy")


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def file_record(path):
    st = os.stat(path)
    return dict(path=os.path.abspath(path), bytes=int(st.st_size), sha256=sha256(path),
                mtime=dt.datetime.fromtimestamp(st.st_mtime, dt.timezone.utc).isoformat())


def _git(cwd, *args):
    try:
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=10,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001 - not a git checkout / git missing
        return None


def package_version(name):
    """{version, path, git_sha, git_describe, dirty} for an importable package (None if not importable)."""
    try:
        mod = importlib.import_module(name)
    except Exception:  # noqa: BLE001
        return None
    path = os.path.dirname(os.path.abspath(getattr(mod, "__file__", "") or ""))
    rec = dict(version=getattr(mod, "__version__", None), path=path)
    if path:
        rec["git_sha"] = _git(path, "rev-parse", "HEAD")
        rec["git_describe"] = _git(path, "describe", "--tags", "--always", "--dirty")
        st = _git(path, "status", "--porcelain", "--untracked-files=no")
        rec["dirty"] = bool(st) if st is not None else None
    return rec


def code_versions(packages=DEFAULT_PACKAGES):
    return {p: v for p in packages if (v := package_version(p)) is not None}


def now_utc():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
