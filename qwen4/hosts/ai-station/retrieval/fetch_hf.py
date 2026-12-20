"""Downloads files of a Hugging Face model repository at one commit and checks each against the Hub's hash.

LFS files are checked against their sha256, the others against their git blob id (sha1 of "blob <size>\\0" and
the content). A file that is already there with the right hash is kept; one that is not is fetched again. Python
standard library only.

    python3 fetch_hf.py REPO REVISION DIR [PATTERN ...]     # PATTERN: fnmatch globs of the paths to fetch
"""

import fnmatch
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

HUB = "https://huggingface.co"
CHUNK = 1 << 22


def tree(repo: str, revision: str) -> list[dict[str, object]]:
    url = f"{HUB}/api/models/{repo}/tree/{revision}?recursive=true"
    with urllib.request.urlopen(url, timeout=60) as r:
        entries: list[dict[str, object]] = json.load(r)
    return [e for e in entries if e.get("type") == "file"]


def hashes(path: Path, size: int) -> tuple[str, str]:
    """sha256 and git blob sha1 of a file."""
    sha256 = hashlib.sha256()
    blob = hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as f:
        while data := f.read(CHUNK):
            sha256.update(data)
            blob.update(data)
    return sha256.hexdigest(), blob.hexdigest()


def matches(path: Path, entry: dict[str, object]) -> bool:
    size = int(str(entry["size"]))
    if not path.is_file() or path.stat().st_size != size:
        return False
    sha256, blob = hashes(path, size)
    lfs = entry.get("lfs")
    if isinstance(lfs, dict):
        return sha256 == lfs["oid"]
    return blob == entry["oid"]


def fetch(repo: str, revision: str, entry: dict[str, object], dest: Path) -> None:
    name = str(entry["path"])
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(f"{HUB}/{repo}/resolve/{revision}/{name}", timeout=60) as r, part.open("wb") as f:
        while data := r.read(CHUNK):
            f.write(data)
    if not matches(part, entry):
        part.unlink()
        sys.exit(f"[fetch_hf] {repo}@{revision} {name}: the download does not match the Hub's hash")
    part.replace(dest)


def main() -> None:
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    repo, revision, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    patterns = sys.argv[4:] or ["*"]
    entries = [e for e in tree(repo, revision) if any(fnmatch.fnmatch(str(e["path"]), p) for p in patterns)]
    if not entries:
        sys.exit(f"[fetch_hf] {repo}@{revision} has no file matching {patterns}")
    for entry in entries:
        dest = out / str(entry["path"])
        if matches(dest, entry):
            print(f"[fetch_hf] {entry['path']}: present, hash ok", flush=True)
            continue
        print(f"[fetch_hf] {entry['path']}: fetching {int(str(entry['size'])) / 1e9:.2f} GB", flush=True)
        fetch(repo, revision, entry, dest)
        print(f"[fetch_hf] {entry['path']}: hash ok", flush=True)


if __name__ == "__main__":
    main()
