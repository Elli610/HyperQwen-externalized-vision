"""Keeps llama-swap's activity store small: requests older than a month to compressed files, and a size limit.

llama-swap keeps every request in the file of `store.path` (llama-swap.yaml) and never prunes it. When its rows take
more than --limit bytes, this deletes the oldest in batches until they take --prune-to of it; SQLite reuses the
freed pages, so the file stops growing at about the limit. llama-swap writes in WAL mode and waits up to 5 s on a
lock, so the batches stay short. Run every hour by activity-prune.timer, with the Python standard library only.

Requests older than --archive-days (30; 0: never) leave the store for ARCHIVE/activity-YYYY-MM.jsonl.zst, one JSON
line a request, compressed at zstd's level 19 (xz where Python is older than 3.14): the Activity page then shows the
last month. A batch is appended and synced before its rows are deleted. Read one back with
`zstd -dc activity-2026-12.jsonl.zst` or `python3 -c "from compression import zstd; ..."`.

    python3 activity-prune.py STORE [--archive-days 30] [--archive-dir DIR] [--limit 200e9] [--prune-to 0.95]
"""

import argparse
import json
import os
import sqlite3
import time
from pathlib import Path

try:
    from compression import zstd

    def compress(data: bytes) -> bytes:
        return zstd.compress(data, level=19)

    SUFFIX = ".jsonl.zst"
except ImportError:  # Python < 3.14
    import lzma

    def compress(data: bytes) -> bytes:
        return lzma.compress(data, preset=9)

    SUFFIX = ".jsonl.xz"

BATCH = 20_000


def used_bytes(db: sqlite3.Connection) -> int:
    page_size = db.execute("PRAGMA page_size").fetchone()[0]
    pages = db.execute("PRAGMA page_count").fetchone()[0]
    free = db.execute("PRAGMA freelist_count").fetchone()[0]
    return int((pages - free) * page_size)


def archive(db: sqlite3.Connection, directory: Path, days: float) -> int:
    """Requests older than `days` to a compressed file a month, then out of the store; how many moved."""
    cutoff = int(time.time() - days * 86400)
    moved = 0
    while True:
        cur = db.execute("SELECT * FROM activity WHERE ts_created < ? ORDER BY id LIMIT ?", (cutoff, BATCH))
        rows = cur.fetchall()
        if not rows:
            return moved
        columns = [d[0] for d in cur.description]
        months: dict[str, list[str]] = {}
        for row in rows:
            record = dict(zip(columns, row, strict=True))
            month = time.strftime("%Y-%m", time.gmtime(record["ts_created"]))
            months.setdefault(month, []).append(json.dumps(record, separators=(",", ":")))
        directory.mkdir(parents=True, exist_ok=True)
        for month, lines in months.items():
            # a frame a batch: zstd -dc (and xz -dc) read concatenated frames as one stream
            with open(directory / f"activity-{month}{SUFFIX}", "ab") as f:
                f.write(compress(("\n".join(lines) + "\n").encode()))
                f.flush()
                os.fsync(f.fileno())
        # exactly the rows written: the oldest ids among those past the cutoff
        last_id = rows[-1][columns.index("id")]
        db.execute("DELETE FROM activity WHERE id <= ? AND ts_created < ?", (last_id, cutoff))
        moved += len(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("store", type=Path)
    p.add_argument("--limit", type=float, default=200e9, help="bytes of rows that start a prune (default: 200 GB)")
    p.add_argument("--prune-to", type=float, default=0.95, help="fraction of --limit a prune stops at")
    p.add_argument("--archive-days", type=float, default=30, help="requests older than this many days leave (0: never)")
    p.add_argument("--archive-dir", type=Path, help="where the monthly files go (default: archive/ next to STORE)")
    args = p.parse_args()

    if not args.store.exists():
        print(f"[activity-prune] {args.store} does not exist yet")
        return
    # mode=rw: never create an empty file in llama-swap's place; autocommit, one transaction a batch
    db = sqlite3.connect(f"file:{args.store}?mode=rw", uri=True, timeout=30, isolation_level=None)
    used = used_bytes(db)
    rows = db.execute("SELECT COUNT(*) FROM activity").fetchone()[0]
    print(f"[activity-prune] {rows} requests in {used / 1e9:.2f} GB, limit {args.limit / 1e9:.0f} GB")
    if args.archive_days > 0:
        directory = args.archive_dir or args.store.parent / "archive"
        moved = archive(db, directory, args.archive_days)
        if moved:
            used = used_bytes(db)
            print(f"[activity-prune] {moved} requests older than {args.archive_days:g} days moved to {directory}")
    if used > args.limit:
        target = args.limit * args.prune_to
        deleted = 0
        while used > target:
            cur = db.execute("DELETE FROM activity WHERE id IN (SELECT id FROM activity ORDER BY id LIMIT ?)", (BATCH,))
            if cur.rowcount == 0:
                break
            deleted += cur.rowcount
            used = used_bytes(db)
        print(f"[activity-prune] deleted the {deleted} oldest requests, {used / 1e9:.2f} GB left")
    db.close()


if __name__ == "__main__":
    main()
