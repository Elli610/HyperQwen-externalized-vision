"""Check disk-kv on CPU:
python qwen4/bench/test_disk_kv.py

Needs the installed Qwen4 track, no GPU. With HQ_DISK_KV_DIR set, what the HOST_KV pool and the HOST_CHATS pools
evict goes to files, and a lookup that misses reads it back (vllm/v1/hisparse/hq_disk_kv.py). Checked here: a store
never holds more than its cap and deletes the least recently used files first; a file of another size is a miss and
is forgotten; the host pool writes an evicted block and a lookup brings the same bytes back with the hash published;
an index pool brings back an evicted chunk through lookup; a GDN pool keeps on disk only the state a request ended
on; a read back never evicts a block or a chunk that the same step already found (held until the step ends).
"""
import os
import shutil
import tempfile
import unittest

import torch

from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHash, make_block_hash_with_group_id
from vllm.v1.hisparse import hq_disk_kv
from vllm.v1.hisparse.block_pool import SharedEventQueueBlockPool
from vllm.v1.kv_offload.base import (CompletedTransfer, LookupResult, ReqContext, StepEndContext, StoreTrigger,
                                     make_offload_key)
from vllm.v1.kv_offload.cpu.per_group_spec import DiskBackedCPUOffloadingManager

TRIGGER = StoreTrigger.ON_COMPUTE
ROWS, ROW_BYTES = 4, 4096


class Tier(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        os.environ["HQ_DISK_KV_DIR"] = self.root
        os.environ["HQ_DISK_KV_GB"] = "1"
        hq_disk_kv._stores.clear()

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)
        os.environ.pop("HQ_DISK_KV_DIR", None)
        hq_disk_kv._stores.clear()
        hq_disk_kv._group_tensors.clear()
        hq_disk_kv.register_host_caches((), 0, torch.device("cpu"))


def on_disk(store):
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, files in os.walk(store.root) for f in files)


class Store(Tier):
    def test_the_store_never_holds_more_than_its_cap_and_drops_the_oldest(self):
        store = hq_disk_kv.DiskStore("kv", self.root, cap_bytes=10 * 4096)
        for i in range(20):
            buf = torch.full((4096,), i, dtype=torch.uint8)
            store.save(bytes([i]) * 8, [memoryview(buf.numpy())])
            self.assertLessEqual(on_disk(store), store.cap_bytes)
            self.assertEqual(on_disk(store), store.used)
        self.assertEqual(sorted(k[0] for k in store.files), list(range(10, 20)))
        out = torch.zeros(4096, dtype=torch.uint8)
        self.assertTrue(store.load(bytes([15]) * 8, [memoryview(out.numpy())])[0])
        self.assertTrue(bool((out == 15).all()))
        self.assertFalse(store.load(bytes([3]) * 8, [memoryview(out.numpy())])[0])

    def test_a_file_of_another_size_is_a_miss_and_forgotten(self):
        store = hq_disk_kv.DiskStore("kv", self.root, cap_bytes=1 << 20)
        store.save(b"k" * 8, [memoryview(torch.ones(4096, dtype=torch.uint8).numpy())])
        self.assertFalse(store.load(b"k" * 8, [memoryview(torch.zeros(8192, dtype=torch.uint8).numpy())])[0])
        self.assertFalse(store.has(b"k" * 8))
        self.assertEqual(store.used, 0)


class HostPool(Tier):
    """The HiSparse host pool (attention K/V): block b is rows b * ROWS of every layer."""

    def pool(self, blocks=4):
        self.layers = [torch.zeros(blocks * ROWS, ROW_BYTES, dtype=torch.uint8) for _ in range(2)]
        hq_disk_kv.register_host_caches(tuple(self.layers), ROWS, torch.device("cpu"))
        owner = BlockPool(num_gpu_blocks=blocks, enable_caching=True, hash_block_size=ROWS)
        return SharedEventQueueBlockPool(num_gpu_blocks=blocks, enable_caching=True, hash_block_size=ROWS,
                                         event_owner=owner)

    def fill(self, block, value):
        for layer in self.layers:
            layer[block.block_id * ROWS:(block.block_id + 1) * ROWS] = value

    def rows(self, block):
        return [layer[block.block_id * ROWS:(block.block_id + 1) * ROWS] for layer in self.layers]

    def test_an_evicted_block_comes_back_with_its_bytes_and_its_hash(self):
        pool = self.pool()
        hashes = [BlockHash(bytes([i]) * 32) for i in (1, 2, 3)]
        for value, block_hash in enumerate(hashes, start=1):
            block = pool.get_new_blocks(1)[0]
            self.fill(block, value)
            pool._insert_block_hash(make_block_hash_with_group_id(block_hash, 0), block, num_tokens=ROWS)
            pool.free_blocks([block])
        # three new blocks evict the three cached ones: each is written first
        for block in pool.get_new_blocks(3):
            self.fill(block, 99)
            pool.free_blocks([block])
        disk = hq_disk_kv.store("kv")
        self.assertEqual(disk.stats["saved"], 3)
        self.assertIsNone(super(SharedEventQueueBlockPool, pool).get_cached_block(hashes[0], [0]))
        got = pool.get_cached_block(hashes[0], [0])
        self.assertIsNotNone(got)
        self.assertEqual(got[0].block_hash, make_block_hash_with_group_id(hashes[0], 0))
        self.assertTrue(all(bool((rows == 1).all()) for rows in self.rows(got[0])))
        # now cached in the pool: the next lookup finds it there, without the disk
        self.assertEqual(pool.get_cached_block(hashes[0], [0]), got)
        self.assertEqual(disk.stats["restored"], 1)
        self.assertIsNone(pool.get_cached_block(BlockHash(b"\x09" * 32), [0]))

    def test_a_read_back_does_not_evict_a_block_the_step_already_found(self):
        # three usable blocks hold a chat; freed tail first as vLLM does, its third block goes first
        pool = self.pool()
        hashes = [BlockHash(bytes([i]) * 32) for i in (1, 2, 3, 4)]
        chat = pool.get_new_blocks(3)
        for value, (block, block_hash) in enumerate(zip(chat, hashes[:3], strict=True), start=1):
            self.fill(block, value)
            pool._insert_block_hash(make_block_hash_with_group_id(block_hash, 0), block, num_tokens=ROWS)
        pool.free_blocks(reversed(chat))
        # another chat's block pushes the third one out: on the disk now
        hq_disk_kv.note_worker_step()
        other = pool.get_new_blocks(1)[0]
        self.fill(other, 4)
        pool._insert_block_hash(make_block_hash_with_group_id(hashes[3], 0), other, num_tokens=ROWS)
        pool.free_blocks([other])
        self.assertIsNone(super(SharedEventQueueBlockPool, pool).get_cached_block(hashes[2], [0]))
        hq_disk_kv.note_worker_step()
        first, second = pool.get_cached_block(hashes[0], [0]), pool.get_cached_block(hashes[1], [0])
        third = pool.get_cached_block(hashes[2], [0])
        self.assertIsNotNone(third)
        # the read took the other chat's block, not the two this step had found
        for value, got in ((1, first), (2, second), (3, third)):
            self.assertEqual(got[0].block_hash, make_block_hash_with_group_id(hashes[value - 1], 0))
            self.assertTrue(all(bool((rows == value).all()) for rows in self.rows(got[0])))
            self.assertEqual(got[0].ref_cnt, 1)
        self.assertIsNone(super(SharedEventQueueBlockPool, pool).get_cached_block(hashes[3], [0]))
        # the next step lets them go
        hq_disk_kv.note_worker_step()
        pool.get_num_free_blocks()
        self.assertEqual([got[0].ref_cnt for got in (first, second, third)], [0, 0, 0])

    def test_without_the_directory_nothing_is_written(self):
        os.environ.pop("HQ_DISK_KV_DIR")
        pool = self.pool()
        self.assertIsNone(pool._disk)


def key(i, group):
    return make_offload_key(str(i).encode(), group)


class GroupPools(Tier):
    """The HOST_CHATS pools: chunk c is row c of every layer tensor of the group."""

    def manager(self, position, kind, last_state_only, chunks=2):
        self.tensor = torch.zeros(chunks, ROW_BYTES, dtype=torch.int8)
        hq_disk_kv.register_group_tensors(position, [self.tensor])
        return DiskBackedCPUOffloadingManager(
            num_chunks=chunks, cache_policy="lru", cache_policy_module_path=None, enable_events=False,
            store_threshold=0, max_tracker_size=64_000, disk=hq_disk_kv.store(kind), position=position,
            last_state_only=last_state_only)

    def store(self, manager, keys, c, value):
        manager.on_new_request(c)
        out = manager.prepare_store(keys, c, trigger=TRIGGER)
        self.assertIsNotNone(out)
        for chunk_id in out.store_spec.block_ids.tolist():
            self.tensor[chunk_id] = value
        manager.on_step_end(StepEndContext(transfers=[
            CompletedTransfer(keys=list(out.keys_to_store), req_context=c, trigger=TRIGGER, success=True)]))
        return out

    def test_an_index_chunk_comes_back_through_lookup(self):
        manager = self.manager(0, "index", last_state_only=False)
        c = ReqContext(req_id="a")
        self.store(manager, [key(1, 0)], c, value=11)
        self.store(manager, [key(2, 0)], c, value=22)
        self.store(manager, [key(3, 0)], ReqContext(req_id="b"), value=33)
        disk = hq_disk_kv.store("index")
        self.assertTrue(disk.has(key(1, 0)))
        back = ReqContext(req_id="c")
        manager.on_new_request(back)
        self.assertIs(manager.lookup(key(1, 0), back), LookupResult.HIT)
        chunk = manager._policy.get(key(1, 0))
        self.assertTrue(chunk.is_ready)
        self.assertTrue(bool((self.tensor[chunk.chunk_id] == 11).all()))
        self.assertIs(manager.lookup(key(9, 0), back), LookupResult.MISS)

    def test_a_read_back_does_not_evict_a_chunk_the_step_already_found(self):
        manager = self.manager(0, "index", last_state_only=False)
        a, b = ReqContext(req_id="a"), ReqContext(req_id="b")
        self.store(manager, [key(1, 0)], a, value=11)
        self.store(manager, [key(2, 0)], a, value=22)
        self.store(manager, [key(3, 0)], b, value=33)  # evicts key 1: on the disk
        back = ReqContext(req_id="c")
        manager.on_new_request(back)
        # key 2 is in memory and the oldest; key 1 comes back from the disk and must take key 3's slot
        self.assertIs(manager.lookup(key(2, 0), back), LookupResult.HIT)
        self.assertIs(manager.lookup(key(1, 0), back), LookupResult.HIT)
        self.assertIsNotNone(manager._policy.get(key(2, 0)))
        self.assertIsNone(manager._policy.get(key(3, 0)))
        spec = manager.prepare_load([key(2, 0), key(1, 0)], back)
        values = [int(self.tensor[c][0]) for c in spec.block_ids.tolist()]
        self.assertEqual(values, [22, 11])
        manager.on_step_end(StepEndContext(transfers=[CompletedTransfer(
            keys=[key(2, 0), key(1, 0)], req_context=back, trigger=None, success=True)]))
        self.assertEqual([manager._policy.get(k).ref_cnt for k in (key(2, 0), key(1, 0))], [0, 0])

    def test_a_gdn_pool_keeps_on_disk_only_the_state_a_request_ended_on(self):
        manager = self.manager(1, "gdn", last_state_only=True, chunks=3)
        c = ReqContext(req_id="a")
        keys = [key(n, 1) for n in (1, 2, 3)]
        for position, k in zip((1472, 2944, 4416), keys, strict=True):
            c._offload_key_positions[k] = position
        for n, k in enumerate(keys, start=1):
            self.store(manager, [k], c, value=n)
        manager.on_request_finished(c)
        other = ReqContext(req_id="b")
        for n in (4, 5, 6):
            self.store(manager, [key(n, 1)], other, value=n)
        disk = hq_disk_kv.store("gdn")
        self.assertEqual([disk.has(k) for k in keys], [False, False, True])


if __name__ == "__main__":
    unittest.main(verbosity=2)
