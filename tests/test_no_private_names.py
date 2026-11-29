"""The public repository names no outside collaborator who asked not to be named (decision of 2026-11-28).

The names are not written here: the test compares the SHA-256 of every word of every tracked text file with the
hashes of the withheld names, so the guard itself does not publish them. Skipped where git is unavailable.
"""
import hashlib
import re
import subprocess
from pathlib import Path

import pytest

WITHHELD = {
    "c7e1c51586f50b3e65090b4cf0c32e83fc0e9ec6eb1a0419e6d239710654611e",
    "8d819b4d3e1a18daf397a1459d2d3d642693c4a39e339f78c05a257d6a40f1ab",
}
ROOT = Path(__file__).resolve().parents[1]


def _tracked() -> list[Path]:
    try:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git is not available")
    return [ROOT / p for p in out.decode().split("\0") if p]


def test_no_tracked_file_carries_a_withheld_name():
    found = []
    for path in _tracked():
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue                                   # binary or unreadable: not text
        for n, line in enumerate(text.splitlines(), 1):
            for w in re.findall(r"[a-z]+", line.lower()):
                if hashlib.sha256(w.encode()).hexdigest() in WITHHELD:
                    found.append(f"{path.relative_to(ROOT)}:{n}")
    assert not found, f"a withheld name appears in: {found}"
