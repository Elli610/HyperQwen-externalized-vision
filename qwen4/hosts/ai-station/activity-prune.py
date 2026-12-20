"""Keeps llama-swap's activity store under a size limit, the oldest requests deleted first.

llama-swap keeps every request in the file of `store.path` (llama-swap.yaml) and never prunes it. When its rows take
more than --limit bytes, this deletes the oldest in batches until they take --prune-to of it; SQLite reuses the
freed pages, so the file stops growing at about the limit. llama-swap writes in WAL mode and waits up to 5 s on a
lock, so the batches stay short. Run every hour by activity-prune.timer, with the Python standard library only.

    python3 activity-prune.py STORE [--limit 200e9] [--prune-to 0.95]
"""

import argparse
import sqlite3
from pathlib import Path

BATCH = 20_000


def used_bytes(db: sqlite3.Connection) -> int:
    page_size = db.execute("PRAGMA page_size").fetchone()[0]
    pages = db.execute("PRAGMA page_count").fetchone()[0]
    free = db.execute("PRAGMA freelist_count").fetchone()[0]
    return int((pages - free) * page_size)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("store", type=Path)
    p.add_argument("--limit", type=float, default=200e9, help="bytes of rows that start a prune (default: 200 GB)")
    p.add_argument("--prune-to", type=float, default=0.95, help="fraction of --limit a prune stops at")
    args = p.parse_args()

    if not args.store.exists():
        print(f"[activity-prune] {args.store} does not exist yet")
        return
    # mode=rw: never create an empty file in llama-swap's place; autocommit, one transaction a batch
    db = sqlite3.connect(f"file:{args.store}?mode=rw", uri=True, timeout=30, isolation_level=None)
    used = used_bytes(db)
    rows = db.execute("SELECT COUNT(*) FROM activity").fetchone()[0]
    print(f"[activity-prune] {rows} requests in {used / 1e9:.2f} GB, limit {args.limit / 1e9:.0f} GB")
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
