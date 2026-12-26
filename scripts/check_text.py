"""Check that no tracked file contains an em dash or an en dash (U+2014, U+2013).

Reads every file git tracks as UTF-8 and skips files that are not text. Exits 1 and prints file:line for
each hit. The characters are built from their code points so that this file does not contain them.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BANNED = {chr(0x2014): "U+2014", chr(0x2013): "U+2013"}


def hits(text: str) -> list[tuple[int, str]]:
    return [(i, name) for i, line in enumerate(text.split("\n"), 1) for c, name in BANNED.items() if c in line]


def tracked(root: Path) -> list[Path]:
    out = subprocess.run(["git", "-C", str(root), "ls-files", "-z"], check=True, capture_output=True).stdout
    return [root / n for n in out.decode().split("\0") if n]


def main(root: Path = ROOT) -> int:
    texts = found = 0
    for path in tracked(root):
        if not path.is_file():  # deleted in the working tree
            continue
        try:
            text = path.read_bytes().decode("utf-8")
        except UnicodeDecodeError:
            continue
        texts += 1
        for line, name in hits(text):
            found += 1
            print(f"{path.relative_to(root)}:{line}: {name}")
    print(f"text check: {'FAIL' if found or not texts else 'PASS'}, {texts} text files, {found} lines with a hit")
    return 1 if found or not texts else 0


if __name__ == "__main__":
    sys.exit(main())
