"""Look for private data in the working tree and in the whole Git history.

    python tools/privacy_scan.py [--words FILE]

FILE lists, one per line, words that must not appear (names, employers, places).  It is
private too: keep it outside the repository.  Exits with status 1 if anything is found.
This complements a secret scanner such as gitleaks; it does not replace one.
PDF files are read with pdftotext, from poppler.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_TYPES = {
    ".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aiff", ".pt", ".pth", ".npz", ".npy",
    ".safetensors", ".bin", ".ckpt", ".gguf", ".env", ".pem", ".key",
}
LARGEST = 2_000_000
PATTERNS = {
    "home folder": r"/(?:Users|home)/(?!\.\.\.)[A-Za-z0-9._-]+|[A-Za-z]:\\Users\\",
    "temporary folder": r"/private/(?:tmp|var)/" r"|/var/" r"folders/",
    "email address": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}",
    "IP address": r"(?<![\d.])(?!127\.0\.0\.1|0\.0\.0\.0)(?:\d{1,3}\.){3}\d{1,3}(?![\d.])",
    "token": r"(?:hf_|ghp_|gho_|github_pat_|sk-|xox[bp]-|AKIA)[A-Za-z0-9_-]{12,}",
    "private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
}
ALLOWED = {"noreply@anthropic.com"}
NOT_A_MAILBOX = (".invalid", "@example.com")


def git(*arguments, text=True):
    return subprocess.run(["git", "-C", str(ROOT), *arguments], capture_output=True, text=text, check=True).stdout


def files_now():
    for name in git("ls-files", "--cached", "--others", "--exclude-standard").splitlines():
        path = ROOT / name
        if path.is_file():
            yield name, path.read_bytes()


def files_ever():
    """Every version of every file in every commit, once."""
    seen = set()
    for line in git("rev-list", "--all", "--objects").splitlines():
        digest, _, name = line.partition(" ")
        if name and digest not in seen and git("cat-file", "-t", digest).strip() == "blob":
            seen.add(digest)
            yield f"{name} ({digest[:8]})", git("cat-file", "blob", digest, text=False)


def commits():
    log = git("log", "--all", "--format=%H%x00%an <%ae>%x00%cn <%ce>%x00%B%x01")
    for entry in filter(str.strip, log.split("\x01")):
        digest, author, committer, message = entry.strip().split("\x00")
        yield f"commit {digest[:8]}", f"{author}\n{committer}\n{message}".encode()


def readable(data: bytes) -> str:
    """The text of a file.  For a PDF, what its pages say and everything outside its compressed streams."""
    if data.startswith(b"%PDF"):
        pages = subprocess.run(["pdftotext", "-", "-"], input=data, capture_output=True, check=True).stdout
        data = pages + re.sub(rb"stream\r?\n.*?endstream", b"", data, flags=re.DOTALL)
    return data.decode("utf-8", "ignore")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--words", type=Path)
    arguments = parser.parse_args()
    patterns = {name: re.compile(p) for name, p in PATTERNS.items()}
    if arguments.words:
        words = [w.strip() for w in arguments.words.read_text(encoding="utf-8").splitlines() if w.strip()]
        patterns["private word"] = re.compile("|".join(rf"(?<!\w){re.escape(w)}(?!\w)" for w in words), re.IGNORECASE)

    sources = {"now": files_now()}
    if git("rev-list", "--all", "--count").strip() != "0":
        sources |= {"history": files_ever(), "commit": commits()}
    found = checked = 0
    for where, items in sources.items():
        for name, data in items:
            checked += 1
            problems = []
            if Path(name.split(" (")[0]).suffix.lower() in FORBIDDEN_TYPES:
                problems.append("forbidden file type")
            if len(data) > LARGEST:
                problems.append(f"large file, {len(data):,} bytes")
            text = readable(data)
            for kind, pattern in patterns.items():
                for match in set(pattern.findall(text)) - ALLOWED:
                    if not match.endswith(NOT_A_MAILBOX):
                        problems.append(f"{kind}: {match}")
            for problem in problems:
                print(f"{where}: {name}: {problem}")
            found += len(problems)
    print(f"{checked} files, versions and commits checked; {found} problems")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
