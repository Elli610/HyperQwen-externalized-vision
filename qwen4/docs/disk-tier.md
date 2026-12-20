# A disk tier behind HOST_KV and HOST_CHATS (design)

Status: design, no code yet. Goal: chats that leave the host pools come back from an NVMe SSD instead of being read
again, with up to 500 GB of disk, on ai-station (RTX 3090, 59 GiB of host memory, Samsung 9100 PRO 2 TB, ext4).
Every reference below is to the image's vLLM (`/app/venv/lib/python3.12/site-packages/vllm/`) or this fork's
`qwen4/`.

## Why

With `HOST_KV=42 HOST_CHATS=12` a chat's context stays in 42 GiB of host memory: about 4.0M tokens, enough for the
target load (4 agents at 500k and 6 at 260k, about 3.6M tokens). A chat pushed out by newer ones is read again from
its first token when it comes back: a 500k-token context takes about 127 s ([Long contexts](long-contexts.md)),
against 0.8 s when it is still in the pool. Sessions that come back after hours or days are the case for a disk
tier.

| | per token | 500 GB holds |
|---|---|---|
| attention K/V (22 layers in `MODE=mtp`, 512 B per layer) | 11.3 KB | |
| sparse-attention index | 0.7 KB | |
| together | 12 KB | ~41M tokens, ~80 contexts of 500k |
| a GDN state (two kept per chat in `HOST_CHATS`) | 47 MB each | |

A 500k-token context is about 6 GB on disk. The 9100 PRO reads sequentially well above 6 GB/s on paper, so the
target is a 500k context back in about 1-2 s. That speed has to be measured (phase 0).

## How a chat is cached today

Three parts, in two places. A chat comes back only up to the deepest point where all three are present.

- **The attention K/V: the `HOST_KV` pool.** `HiSparseConnector` and the HiSparse coordinator (`v1/hisparse/`).
  The pool is vLLM's own prefix-cache block pool, moved to pinned host memory: `bind_host_pool` swaps the group's
  pool for a `SharedEventQueueBlockPool` with `medium=MEDIUM_CPU` (`v1/core/single_type_kv_cache_manager.py`).
  Blocks are keyed by block hash. Freed blocks wait in vLLM's LRU free queue, and a block taken for a new request
  is evicted by dropping its hash (`_maybe_evict_cached_block`, `v1/core/block_pool.py`). The data is simply
  overwritten. In memory, a block is one slab per attention layer (`hisparse/worker.py`, `_restore_pages`,
  `_enqueue_transfers`).
- **The index and the GDN states: `HOST_CHATS`.** `OffloadingConnector` with `PerGroupCPUOffloadingSpec`
  (`v1/kv_offload/cpu/per_group_spec.py`). Offloaded groups are the HiSparse indexer groups and the Mamba (GDN)
  groups (`offloading/config.py`, `get_offloading_group_ids`). Each group has its own pinned pool and LRU manager,
  keyed by block hash plus group index (`v1/kv_offload/base.py`, `OffloadKey`). The index is a prefix group. GDN
  states form a window of one chunk, `2 * HOST_CHATS` of them in all.
- **How they meet.** `MultiConnector` asks `HiSparseConnector` first, which always answers 0
  (`hisparse/connector.py`), then `OffloadingConnector`. The latter bounds its hit by the K/V group's own cached
  prefix in the pool (`offloading_connector.py`, `_bounding_group_ids`, `_max_loadable_tokens`). Its scheduler
  takes the minimum over groups: a prefix of index chunks, and a GDN state at the boundary
  (`offloading/scheduler.py`, `_lookup_complete_chunks`).

Consequences for a disk tier:

1. Putting only the index and GDN states on disk gains nothing. The hit stays bounded by the K/V still in RAM.
2. The K/V tier has to live where the hit is computed. `MultiConnector` takes the first connector that answers more
   than 0, so a separate disk connector next to `OffloadingConnector` cannot combine its K/V hit with the other
   groups.
3. An import path into the host pool exists. For external tokens, the host group allocates fresh pages and marks
   them as a pending import (`allocate_external_computed_blocks`, `record_pending_host_import`). The connector
   fills them, and `finish_host_import` makes them readable on `finished_recving` (`hisparse/connector.py`,
   `hisparse/coordinator.py`). Admission reserves the pages (`size_import`, `reserved_import_pages`) and never
   preempts an import. Today this path carries K/V that are already in the pool; whether it accepts pages written
   from outside is the first thing to verify.

## Design

### One connector, a fourth kind of group

Extend `PerGroupCPUOffloadingSpec` into a `PerGroupTieringOffloadingSpec` that handles three kinds of group:

| group | RAM tier | disk tier |
|---|---|---|
| HiSparse K/V (`HISPARSE_SOURCE`) | the `HOST_KV` pool itself, no second copy | new: one file per block |
| indexer | as today | new, behind the RAM tier |
| GDN states | as today (`window_states`) | new, behind the RAM tier, only checkpoints that end a prompt |

The K/V group stops being only a bound. Its hit is "in the pool, or on disk", and a disk hit is loaded through the
import pages, so the pool needs no extra RAM. The hit length stays the minimum over groups, computed in one place,
as today.

### Writes: write-through, not on eviction

Every eviction path frees or overwrites the data before anyone is told: the block pool drops the hash, and
`PrepareStoreOutput.evicted_keys` and the offloading events carry keys only. So the disk gets a copy when the data
is complete, as vLLM's tiering does (`v1/kv_offload/tiering/manager.py`, cascade in `complete_store`):

- **K/V:** a block is written once its last token is in the host pool. It stays pinned in the pool (a reference,
  like the tiering cascade's `prepare_read`) until the write is done.
- **Index:** written when the RAM tier's store completes.
- **GDN:** only the state at the end of each request's prompt, taken on the `ON_HANDOFF` store trigger. A state per
  chunk would take 47 MB every 1,472 tokens (32 KB per token, three times the K/V), and only the last one is used
  when a chat comes back.

An evicted block is then already on disk, so RAM eviction stays as cheap as it is now.

Write load: a turn of an agent adds ~4,600 tokens, about 55 MB of K/V and index plus one 47 MB GDN state. At the
prefill speeds on this card (2-5k new tokens/s at depth) that is under 250 MB/s of writes, small next to the
drive. Over a day of heavy use (thousands of turns) it is a few hundred GB, to compare with the drive's TBW rating.

### Files

- One file per block and group: `<root>/<namespace>/<hh>/<hash>_g<group>.bin`. The naming follows `FileMapper`
  (`v1/kv_offload/file_mapper.py`). A K/V file is the 22 layer slabs of one 1,472-token block (~16.6 MB), and a GDN
  file is one state (47 MB). Both sizes suit O_DIRECT reads.
- Each file gets a small header: magic, version, namespace hash, group, payload length, xxh64 of the payload. A
  load that does not verify is a miss, and the file is deleted. The writes have no fsync, as in vLLM's fs tier,
  so a crash can leave a torn file; the checksum catches it.
- Writes go to a temp file, then `rename`, as vLLM's fs tier does (`tiering/fs/io.py`).
- **Namespace:** a hash of everything that changes the bytes:
  - model path and revision, KV dtype and block size;
  - the attention layer list (MTP on or off), the GDN state dtype;
  - the image's patch series (`patches/series` with each patch's sha256).

  A rebuilt image with other kernels then never reads old files. Block hashes must be stable across restarts:
  sha256 prefix hashing and the fixed `NONE_HASH` seed, which is not affected by `PYTHONHASHSEED`
  (`tiering/fs/manager.py`).

### Capacity: 500 GB, the oldest first

vLLM's fs tier has no cap and no eviction. New code:

- An in-memory index of the files: key, size, last use. It is rebuilt at start by scanning the namespace
  directory; other namespaces are deleted or left alone, a setting.
- `DISK_KV=<GB>` sets the cap. Over it, files go in LRU order of last use (a hit counts as a use), deleted by the
  I/O threads.
- Budget shares: K/V and index together, and GDN states apart, so states cannot crowd out the K/V they need. For
  example 450 GB and 50 GB, about 1,000 kept checkpoints.
- A deleted K/V block cuts its chat's hit at that block (prefix semantics). To keep whole chats instead of holes,
  evict whole files of the oldest chat, by last use of its deepest block.

### Reads

- **Lookup** is asynchronous: `RETRY` until the index answers, as `FsAsyncLookupManager` does (`v1/kv_offload/fs/`).
  With the in-memory index above, the answer is immediate, and `RETRY` is left for a slow disk.
- **Load:** K/V files into the import pages, index files and the GDN state into the RAM tier's slots (promotion, as
  in `TieringOffloadingManager._initiate_promotion`), then the existing load to the card.
- Parallel reads: vLLM's fs tier runs a whole job on one thread (`enqueue_load(job_id, 1, …)`). A 500k context is
  ~340 K/V files, so the job is split into one task per file across 16-32 threads, in O_DIRECT.

### Off by default

`DISK_KV=<GB>` and `DISK_KV_DIR=<path>` in `serve.sh`, valid only with `HOST_KV` and `HOST_CHATS` in `MODE=mtp`.
Unset, nothing changes: the spec is today's `PerGroupCPUOffloadingSpec`. The directory is a bind mount in
`docker-compose.yml`, owned by the container's user, outside the models directory.

## Checks

Taken from the methods already used for `HOST_CHATS` ([Long contexts](long-contexts.md)):

1. **Same answers.** A chat brought back from disk gives the same tokens as one read again, with log-probabilities
   within the 0.002 mean difference seen between groupings. Twelve of twelve chats, greedy, at 40k, 260k and 500k.
2. **Across a restart.** Read twelve chats, restart the server, and bring them back from disk with the same answers.
3. **A crash mid-write.** `kill -9` during a heavy write. After a restart, no torn file is read (checksum), and the
   chats come back or are read again.
4. **A full disk.** With `DISK_KV=20`, the cap holds, the oldest chats go first, and the server never stops on
   `ENOSPC`.
5. **Speed.** First-token time of a chat that comes back from disk at 100k, 260k and 500k, with the server idle and
   under the 10-agent load (`qwen4-bench`, `bench/agentic.py`). Decode speed and first-token time of chats that
   never left RAM must not change (write-through runs on the I/O threads).
6. **The n-gram table** (`LOW_RAM=1`) is read from the same NVMe: decode speed during a heavy write.

## Plan

| phase | what | go/no-go |
|---|---|---|
| 0 (~1 day) | Verify the import path takes pages written from outside: a test connector writes known K/V into import pages, and the answers match a read. Measure the NVMe with fio: 16 MB and 47 MB files, O_DIRECT, 1-32 threads, while Qwen4 serves. | If imports cannot take outside pages, the K/V tier needs coordinator changes: plan again. |
| 1 (~3-4 days) | K/V group: write-through, files, namespace, checksum, the capacity index, loads into import pages. | Check 1 on K/V alone, with the index and GDN in RAM. |
| 2 (~2-3 days) | Index and GDN behind the RAM tiers (per-group tiering, prompt-end GDN checkpoints), the one hit computation. | Checks 1-4. |
| 3 (~2 days) | Measurements (checks 5-6), `serve.sh`/compose wiring, docs, patch in the series with its test. | First token from disk at 500k well under the 127 s read. |

About two weeks in all, with phase 0 deciding whether the import path makes this a fork patch or a deeper change.

## The other way: more host memory

The pool holds about 90,000 tokens per GiB (the launcher's figure for `MODE=mtp`). 128 GB of DDR5 instead of 64
would give `HOST_KV` about 100 GiB (~9M tokens, roughly 18 contexts of 500k) with no code. On AM5, four modules usually run at lower speeds than
two. That is still about a quarter of what 500 GB of disk holds, and nothing survives a restart.

## Open questions

- Should the tier be offered upstream (syv-ai/HyperQwen)? Nothing there works on a disk tier for Qwen4 today. The
  closest is issue #33, `TieringOffloadingSpec` on the Qwen3.8 track.
- Is keeping chats across restarts wanted? It costs the namespace and checksum work. Without it, the directory is
  wiped at start and both go away.
- The 450/50 GB split between context and GDN checkpoints.
